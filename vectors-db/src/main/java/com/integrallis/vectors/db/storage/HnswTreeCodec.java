/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.integrallis.vectors.db.storage;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Codec for {@code graph-tree.bin}: the HNSW reachability tree of the {@code graph.bin} beside it
 * (#294).
 *
 * <p>Which parent each record has decides which repairs an append makes, so a graph read back
 * without its tree would build a different graph on its next append than the same graph kept in
 * memory. The file is optional and advisory. A generation without it, or with a file that fails any
 * check below, opens normally and derives the tree on its first append, as generations written
 * before this file existed do. Nothing here is needed to read or search the graph.
 *
 * <p>Layout (little-endian, version 1):
 *
 * <pre>
 * Offset   Size  Field                 Notes
 * ------   ----  --------------------  ------------------------------------------------
 *   0       4    magic                 FileFormat.MAGIC_GRAPH_TREE ("VGTR")
 *   4       4    format version        FileFormat.VERSION_GRAPH_TREE (= 1); exact match
 *   8       4    header length         = 40
 *  12       4    flags                 reserved, must be 0
 *  16       4    numNodes              must equal graph.bin's node count
 *  20       4    root                  must equal graph.bin's entry node
 *  24       8    graph.bin length      must equal the manifest's graphBinLength
 *  32       8    graph.bin CRC32       uint32 zero-extended; must equal the manifest's
 *  40     4*N    parent[N]             int32 per record; parent[root] == root
 *  40+4N    4    self CRC32            CRC32 over bytes [0, 40 + 4N)
 * </pre>
 *
 * <p>The graph.bin length and CRC anchor the tree to one exact graph, and through the manifest's
 * self-CRC to one generation, without a manifest field: a tree copied beside another graph, or left
 * beside a rewritten one, is refused. The structural checks (every parent holds an edge to its
 * child, every chain ends at the root) run when the tree is installed on the decoded graph.
 */
public final class HnswTreeCodec {

  /** Fixed header size before the parent array. */
  public static final int HEADER_LENGTH = 40;

  private HnswTreeCodec() {}

  /**
   * Encodes {@code parents} for the graph whose bytes are {@code graphLength} long with CRC32
   * {@code graphCrc32}.
   */
  public static byte[] encode(int[] parents, int root, long graphLength, long graphCrc32) {
    int n = parents.length;
    int size = HEADER_LENGTH + 4 * n + 4;
    byte[] out = new byte[size];
    ByteBuffer buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN);
    buf.putInt(FileFormat.MAGIC_GRAPH_TREE);
    buf.putInt(FileFormat.VERSION_GRAPH_TREE);
    buf.putInt(HEADER_LENGTH);
    buf.putInt(0);
    buf.putInt(n);
    buf.putInt(root);
    buf.putLong(graphLength);
    buf.putLong(graphCrc32 & 0xFFFF_FFFFL);
    for (int p : parents) {
      buf.putInt(p);
    }
    buf.putInt((int) Checksums.ofBytes(out, 0, size - 4));
    return out;
  }

  /** Size in bytes of a tree file for {@code nodes} records. */
  public static long fileLength(int nodes) {
    return HEADER_LENGTH + 4L * nodes + 4L;
  }

  /**
   * Checks a tree file against a generation's manifest alone: header, self-CRC, node count and the
   * graph.bin anchor. The root and the structural checks need the decoded graph; they run when the
   * tree is installed (see {@link #decode}).
   *
   * @throws IOException naming the first check that failed
   */
  public static void decodeAnchored(
      byte[] bytes, int expectedNodes, long graphLength, long graphCrc32) throws IOException {
    if (bytes.length < HEADER_LENGTH + 4) {
      throw new IOException("graph-tree.bin is " + bytes.length + " bytes, shorter than a header");
    }
    int root = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).getInt(20);
    decode(bytes, expectedNodes, root, graphLength, graphCrc32);
  }

  /**
   * Decodes a tree file and checks it against the graph it claims to describe.
   *
   * @return the parents, one per record
   * @throws IOException naming the first check that failed
   */
  public static int[] decode(
      byte[] bytes, int expectedNodes, int expectedRoot, long graphLength, long graphCrc32)
      throws IOException {
    if (bytes.length < HEADER_LENGTH + 4) {
      throw new IOException("graph-tree.bin is " + bytes.length + " bytes, shorter than a header");
    }
    ByteBuffer buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
    int magic = buf.getInt(0);
    if (magic != FileFormat.MAGIC_GRAPH_TREE) {
      throw new IOException(String.format("graph-tree.bin magic 0x%08x is not VGTR", magic));
    }
    int version = buf.getInt(4);
    if (version != FileFormat.VERSION_GRAPH_TREE) {
      throw new IOException(
          "graph-tree.bin version "
              + version
              + "; this build reads "
              + FileFormat.VERSION_GRAPH_TREE);
    }
    if (buf.getInt(8) != HEADER_LENGTH || buf.getInt(12) != 0) {
      throw new IOException("graph-tree.bin header length or flags are not those of version 1");
    }
    int n = buf.getInt(16);
    if (n < 0 || (long) HEADER_LENGTH + 4L * n + 4L != bytes.length) {
      throw new IOException(
          "graph-tree.bin records " + n + " nodes but is " + bytes.length + " bytes long");
    }
    long stored = buf.getInt(bytes.length - 4) & 0xFFFF_FFFFL;
    long computed = Checksums.ofBytes(bytes, 0, bytes.length - 4);
    if (stored != computed) {
      throw new IOException(
          String.format(
              "graph-tree.bin self-CRC mismatch: stored=0x%08x, computed=0x%08x",
              stored, computed));
    }
    if (n != expectedNodes || buf.getInt(20) != expectedRoot) {
      throw new IOException(
          "graph-tree.bin describes "
              + n
              + " nodes rooted at "
              + buf.getInt(20)
              + "; graph.bin has "
              + expectedNodes
              + " rooted at "
              + expectedRoot);
    }
    if (buf.getLong(24) != graphLength || buf.getLong(32) != (graphCrc32 & 0xFFFF_FFFFL)) {
      throw new IOException("graph-tree.bin was written for a different graph.bin");
    }
    int[] parents = new int[n];
    for (int i = 0; i < n; i++) {
      parents[i] = buf.getInt(HEADER_LENGTH + 4 * i);
    }
    return parents;
  }
}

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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** A bounded, manifest-checksummed directory of immutable ordinal-aligned payload parts. */
public record SegmentedPayload(Kind kind, List<Part> parts) {
  /** Fixed fan-out bound; a subsequent mutation consolidates into ordinary contiguous files. */
  public static final int MAX_PARTS = 32;

  /** Maximum descriptor size; checked before allocating an input buffer. */
  public static final int MAX_BYTES = 16 + 20 * MAX_PARTS;

  private static final int MAGIC = 0x56535054;
  private static final int VERSION = 1;

  /** Payload kind determines filenames; no untrusted filename or path is stored. */
  public enum Kind {
    VECTORS("vectors"),
    METADATA("metadata");
    private final String prefix;

    Kind(String prefix) {
      this.prefix = prefix;
    }

    /** Top-level descriptor filename. */
    public String descriptorName() {
      return prefix + ".bin";
    }

    /** Generation-local part filename, independent of ancestor directory names. */
    public String partName(int ordinal) {
      if (ordinal < 0 || ordinal >= MAX_PARTS) {
        throw new IllegalArgumentException("part ordinal");
      }
      return prefix + "-part-" + String.format(java.util.Locale.ROOT, "%02d", ordinal) + ".bin";
    }
  }

  /** Row count and complete byte identity of one immutable part. */
  public record Part(int rows, long length, long crc32) {
    public Part {
      if (rows <= 0 || length <= 0 || crc32 < 0 || crc32 > 0xffff_ffffL) {
        throw new IllegalArgumentException("invalid payload part");
      }
    }
  }

  public SegmentedPayload {
    java.util.Objects.requireNonNull(kind, "kind");
    parts = List.copyOf(parts);
    if (parts.isEmpty() || parts.size() > MAX_PARTS) {
      throw new IllegalArgumentException("invalid payload part count");
    }
    long rows = parts.stream().mapToLong(Part::rows).sum();
    if (rows > Integer.MAX_VALUE) {
      throw new IllegalArgumentException("too many payload rows");
    }
  }

  /** Total physical rows, including tombstones. */
  public int rows() {
    return parts.stream().mapToInt(Part::rows).sum();
  }

  /** Descriptor bytes, covered by the enclosing generation manifest. */
  public byte[] encode() {
    var out = ByteBuffer.allocate(16 + parts.size() * 20).order(ByteOrder.LITTLE_ENDIAN);
    out.putInt(MAGIC).putInt(VERSION).putInt(kind.ordinal()).putInt(parts.size());
    for (var part : parts) {
      out.putInt(part.rows()).putLong(part.length()).putLong(part.crc32());
    }
    return out.array();
  }

  /** Parses only the descriptor; callers verify its manifest CRC before trusting it. */
  public static SegmentedPayload decode(byte[] bytes, Kind expected) throws IOException {
    if (bytes.length < 36 || bytes.length > MAX_BYTES) {
      throw new IOException("invalid segment descriptor length");
    }
    var in = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
    if (in.getInt() != MAGIC || in.getInt() != VERSION || in.getInt() != expected.ordinal()) {
      throw new IOException("invalid segment descriptor header");
    }
    int count = in.getInt();
    if (count < 1 || count > MAX_PARTS || bytes.length != 16 + count * 20) {
      throw new IOException("invalid segment descriptor part count");
    }
    var parts = new ArrayList<Part>(count);
    try {
      for (int i = 0; i < count; i++) {
        parts.add(new Part(in.getInt(), in.getLong(), in.getLong()));
      }
      return new SegmentedPayload(expected, parts);
    } catch (IllegalArgumentException e) {
      throw new IOException("invalid segment descriptor", e);
    }
  }

  /** Reads a bounded descriptor from a generation directory. */
  public static SegmentedPayload read(Path file, Kind kind) throws IOException {
    long length = Files.size(file);
    if (length < 36 || length > MAX_BYTES) {
      throw new IOException("invalid segment descriptor length");
    }
    return decode(Files.readAllBytes(file), kind);
  }

  /** Verifies complete immutable files; unlike old vector prefixes, trailing bytes are refused. */
  public void verify(Path directory) throws IOException {
    for (int i = 0; i < parts.size(); i++) {
      var expected = parts.get(i);
      var actual = Checksums.ofFile(directory.resolve(kind.partName(i)));
      if (actual.length() != expected.length() || actual.crc32() != expected.crc32()) {
        throw new IOException("invalid immutable payload part: " + kind.partName(i));
      }
    }
  }

  /** Validates the descriptor shape against its enclosing manifest. */
  public void verifyShape(Manifest manifest) throws IOException {
    if (rows() != manifest.liveCount() + manifest.tombstoneCount()) {
      throw new IOException("payload part rows differ from manifest");
    }
    if (kind == Kind.VECTORS) {
      long stride =
          com.integrallis.vectors.storage.memory.AlignmentUtil.alignUp(
              (long) manifest.dimension() * Float.BYTES, 64);
      for (var part : parts) {
        if (part.length() != stride * part.rows()) {
          throw new IOException("invalid vector part extent");
        }
      }
    }
  }
}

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
package com.integrallis.vectors.db;

import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.storage.backend.StorageBackend;
import java.io.IOException;
import java.util.Comparator;
import java.util.HashSet;

/** Cleanup for a single publisher's full-file generation namespace, after CURRENT publication. */
final class FullGenerationRetention {
  private FullGenerationRetention() {}

  static void prune(StorageBackend backend, String prefix, long current, int retain)
      throws IOException {
    var keys = backend.list(prefix + FileFormat.GENERATION_DIR_PREFIX);
    var generations = new HashSet<Long>();
    for (String key : keys) {
      long generation = generation(key, prefix);
      if (generation >= 0 && generation <= current) {
        generations.add(generation);
      }
    }
    String currentManifest =
        prefix + FileFormat.generationDirName(current) + "/" + FileFormat.MANIFEST_FILE;
    if (!keys.contains(currentManifest)) {
      throw new IOException("published manifest missing from listing; refusing retention cleanup");
    }
    var expired =
        new HashSet<>(generations.stream().sorted(Comparator.reverseOrder()).skip(retain).toList());
    if (expired.isEmpty()) {
      return;
    }
    for (String key : keys) {
      if (expired.contains(generation(key, prefix))) {
        backend.delete(key);
      }
    }
    for (String key : backend.list(prefix + FileFormat.GENERATION_DIR_PREFIX)) {
      if (expired.contains(generation(key, prefix))) {
        throw new IOException("retired generation objects remain after cleanup");
      }
    }
  }

  private static long generation(String key, String prefix) {
    if (!key.startsWith(prefix)) {
      return -1;
    }
    int end = key.indexOf('/', prefix.length());
    return end < 0 ? -1 : FileFormat.parseGenerationDirName(key.substring(prefix.length(), end));
  }
}

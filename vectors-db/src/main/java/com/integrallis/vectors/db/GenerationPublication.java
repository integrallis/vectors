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

import com.integrallis.vectors.storage.backend.StorageBackend;
import java.io.IOException;
import java.util.Arrays;

/** Conditional writes shared by the two generation transports. */
final class GenerationPublication {
  private GenerationPublication() {}

  static void immutable(StorageBackend backend, String key, byte[] value) throws IOException {
    var result = backend.conditionalPut(key, value, null);
    if (!result.succeeded() && !Arrays.equals(backend.get(key), value)) {
      throw new IOException("generation object already exists with different content: " + key);
    }
  }

  static void current(
      StorageBackend backend, String key, byte[] value, StorageBackend.StoredValue previous)
      throws IOException {
    if (previous != null && Arrays.equals(previous.value(), value)) return;
    var result = backend.conditionalPut(key, value, previous == null ? null : previous.etag());
    if (!result.succeeded() && !Arrays.equals(backend.get(key), value)) {
      throw new IOException("remote CURRENT changed during publication");
    }
  }
}

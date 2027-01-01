/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Functional Source License, Version 1.1, Apache 2.0 Future License
 * (the "License"); you may not use this file except in compliance with the License.
 *
 *     https://fsl.software/FSL-1.1-ALv2.txt
 *
 * Unless required by applicable law or agreed to in writing, software distributed under
 * the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
 * ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 *
 * Change Date: April 25, 2028
 * Change License: Apache License, Version 2.0
 */
package com.integrallis.vectors.server.dto;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.fasterxml.jackson.databind.DeserializationContext;
import com.fasterxml.jackson.databind.JsonDeserializer;
import java.io.IOException;

/**
 * Deserializers that accept only the JSON literal of their type.
 *
 * <p>Jackson's defaults coerce: {@code 1.5} becomes the long {@code 1}, {@code "42"} becomes {@code
 * 42}, and {@code 1} or {@code "true"} becomes {@code true}. For a setting whose value decides a
 * graph, a coerced value is a silent misconfiguration, so these refuse anything but a JSON integer
 * or a JSON boolean. JSON {@code null} never reaches them; it reads as unset.
 */
final class LiteralJson {

  private LiteralJson() {}

  /** A JSON integer that fits in a {@code long}; nothing else. */
  static final class IntegralLong extends JsonDeserializer<Long> {
    @Override
    public Long deserialize(JsonParser p, DeserializationContext ctxt) throws IOException {
      if (p.currentToken() != JsonToken.VALUE_NUMBER_INT) {
        return (Long)
            ctxt.handleUnexpectedToken(Long.class, p.currentToken(), p, "%s", EXPECTED_INTEGER);
      }
      return p.getLongValue();
    }
  }

  /** {@code true} or {@code false}; nothing else. */
  static final class LiteralBoolean extends JsonDeserializer<Boolean> {
    @Override
    public Boolean deserialize(JsonParser p, DeserializationContext ctxt) throws IOException {
      JsonToken token = p.currentToken();
      if (token == JsonToken.VALUE_TRUE) {
        return Boolean.TRUE;
      }
      if (token == JsonToken.VALUE_FALSE) {
        return Boolean.FALSE;
      }
      return (Boolean) ctxt.handleUnexpectedToken(Boolean.class, token, p, "%s", EXPECTED_BOOLEAN);
    }
  }

  private static final String EXPECTED_INTEGER = "expected a JSON integer";
  private static final String EXPECTED_BOOLEAN = "expected a JSON boolean (true or false)";
}

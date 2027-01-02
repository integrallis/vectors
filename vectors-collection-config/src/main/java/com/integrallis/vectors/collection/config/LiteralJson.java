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
package com.integrallis.vectors.collection.config;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import com.fasterxml.jackson.databind.DeserializationContext;
import com.fasterxml.jackson.databind.JsonDeserializer;
import java.io.IOException;

/**
 * Deserializers that accept only the JSON literal of their type.
 *
 * <p>Jackson's defaults coerce: {@code 1.5} and {@code 4.0} become the integer {@code 1} and {@code
 * 4}, {@code "16"} becomes {@code 16}, and {@code 1} or {@code "true"} becomes {@code true}. For a
 * setting that decides how an index is built, a coerced value is a silent misconfiguration, so
 * these refuse anything but the JSON literal of their type. JSON {@code null} never reaches them;
 * it reads as unset.
 */
final class LiteralJson {

  private static final String EXPECTED_INTEGER = "expected a JSON integer";
  private static final String EXPECTED_NUMBER = "expected a JSON number";
  private static final String EXPECTED_BOOLEAN = "expected a JSON boolean (true or false)";

  private LiteralJson() {}

  /** A JSON integer that fits in an {@code int}; nothing else. */
  static final class IntegralInt extends JsonDeserializer<Integer> {
    @Override
    public Integer deserialize(JsonParser p, DeserializationContext ctxt) throws IOException {
      if (p.currentToken() != JsonToken.VALUE_NUMBER_INT) {
        return (Integer)
            ctxt.handleUnexpectedToken(Integer.class, p.currentToken(), p, "%s", EXPECTED_INTEGER);
      }
      // getIntValue() refuses a value outside the int range instead of truncating it.
      return p.getIntValue();
    }
  }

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

  /** A JSON number, integer or fractional; not a string, boolean or array. */
  static final class LiteralDouble extends JsonDeserializer<Double> {
    @Override
    public Double deserialize(JsonParser p, DeserializationContext ctxt) throws IOException {
      JsonToken token = p.currentToken();
      if (token != JsonToken.VALUE_NUMBER_INT && token != JsonToken.VALUE_NUMBER_FLOAT) {
        return (Double) ctxt.handleUnexpectedToken(Double.class, token, p, "%s", EXPECTED_NUMBER);
      }
      return p.getDoubleValue();
    }
  }
}

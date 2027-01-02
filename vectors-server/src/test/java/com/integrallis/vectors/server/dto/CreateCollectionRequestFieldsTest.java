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

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.annotation.JsonDeserialize;
import java.lang.reflect.Constructor;
import java.lang.reflect.Parameter;
import java.lang.reflect.RecordComponent;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;
import org.junit.jupiter.api.Test;

/**
 * Exhaustiveness guards over every field of {@link CreateCollectionRequest}, so a field added later
 * cannot skip the literal-type or index-type rules.
 */
class CreateCollectionRequestFieldsTest {

  /** Fields that apply to every index type. */
  private static final Set<String> UNIVERSAL =
      Set.of("name", "dimension", "metric", "indexType", "quantizer", "autoCommitThreshold");

  private static final Set<Class<?>> LITERAL_TYPES =
      Set.of(Integer.class, Long.class, Double.class, Boolean.class);

  @Test
  void everyNumberAndBooleanFieldTakesOnlyItsJsonLiteral() throws Exception {
    RecordComponent[] components = CreateCollectionRequest.class.getRecordComponents();
    Constructor<CreateCollectionRequest> canonical =
        CreateCollectionRequest.class.getDeclaredConstructor(
            Arrays.stream(components).map(RecordComponent::getType).toArray(Class<?>[]::new));
    Parameter[] parameters = canonical.getParameters();
    List<String> unguarded =
        Arrays.stream(components)
            .filter(c -> LITERAL_TYPES.contains(c.getType()))
            .filter(
                c -> {
                  JsonDeserialize annotation =
                      parameters[Arrays.asList(components).indexOf(c)].getAnnotation(
                          JsonDeserialize.class);
                  return annotation == null
                      || annotation.using().getEnclosingClass() != LiteralJson.class;
                })
            .map(RecordComponent::getName)
            .toList();
    assertThat(unguarded).isEmpty();
  }

  @Test
  void everyFieldIsUniversalOrBelongsToAnIndexFamily() {
    CreateCollectionRequest request =
        new CreateCollectionRequest(
            null, null, null, null, null, null, null, null, null, null, null, null, null, null,
            null, null, null, null, null, null, null);
    Set<String> family = new TreeSet<>();
    for (CreateCollectionRequest.FamilyField field : request.familyFields()) {
      family.add(field.name());
    }
    Set<String> components = new TreeSet<>();
    for (RecordComponent c : CreateCollectionRequest.class.getRecordComponents()) {
      components.add(c.getName());
    }
    Set<String> unclassified = new TreeSet<>(components);
    unclassified.removeAll(UNIVERSAL);
    unclassified.removeAll(family);
    assertThat(unclassified).as("fields in neither UNIVERSAL nor familyFields()").isEmpty();
    assertThat(components).as("familyFields() names that are not fields").containsAll(family);
    assertThat(family)
        .as("a field both universal and in a family")
        .doesNotContainAnyElementsOf(UNIVERSAL);
  }
}

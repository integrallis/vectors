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
package com.integrallis.vectors.core;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.lang.classfile.ClassFile;
import java.lang.classfile.ClassModel;
import java.lang.classfile.CodeModel;
import java.lang.classfile.MethodModel;
import java.lang.classfile.constantpool.MemberRefEntry;
import java.lang.classfile.constantpool.PoolEntry;
import java.lang.classfile.instruction.InvokeInstruction;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.function.BiFunction;
import java.util.stream.Stream;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorOperators;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Structural rule (#237): no vectors-core main class calls {@code reduceLanes} on a floating-point
 * vector.
 *
 * <p>A float {@code reduceLanes(ADD)} leaves the addition order to the compiler: the interpreter
 * and C1 sum lanes in sequence, C2 uses a tree, so one unchanged vector pair scores one ULP apart
 * on its first and later calls. Float reductions must use a fixed-order helper that reads lanes at
 * constant indices ({@code reduceAdd}, {@code reduceFloatLanes}, {@code reduceLanesFixedTree}).
 *
 * <p>Integer reductions are exempt by type, not by a list of call sites: {@code IntVector}, {@code
 * LongVector}, {@code ShortVector} and {@code ByteVector} addition is associative modulo 2^n, so
 * every order returns identical bits. A call through the untyped {@code Vector} interface is
 * refused, because its element type cannot be proven integral from the bytecode.
 *
 * <p>The rule is checked on the compiled bytecode of every main class, so lambdas, synthetic
 * methods and files added later are covered. The detector is tested against fixtures below, so a
 * green run cannot mean "the scan never looked".
 */
@Tag("unit")
class FloatReductionOrderStructureTest {

  private static final String VECTOR_PACKAGE = "jdk/incubator/vector/";

  /** Integral element types: their lane sum is exact in any order. */
  private static final Set<String> EXACT_OWNERS =
      Set.of(
          VECTOR_PACKAGE + "IntVector",
          VECTOR_PACKAGE + "LongVector",
          VECTOR_PACKAGE + "ShortVector",
          VECTOR_PACKAGE + "ByteVector");

  @Test
  void noMainClassReducesAFloatingPointVectorWithReduceLanes() throws Exception {
    Path classesRoot = mainClassesRoot();
    List<String> violations = new ArrayList<>();
    TreeMap<String, Integer> exactPerClass = new TreeMap<>();
    try (Stream<Path> files = Files.walk(classesRoot)) {
      for (Path file : files.filter(path -> path.toString().endsWith(".class")).toList()) {
        ClassModel model = ClassFile.of().parse(Files.readAllBytes(file));
        Scan scan = scan(model);
        violations.addAll(scan.violations());
        if (scan.exact() > 0) exactPerClass.put(model.thisClass().asInternalName(), scan.exact());
      }
    }

    // Observability: the scan must reach the integer reductions it exempts, or it read nothing.
    assertThat(exactPerClass)
        .as("integer reduceLanes call sites found under %s", classesRoot)
        .containsKey("com/integrallis/vectors/core/PanamaVectorUtilSupport");
    assertThat(violations)
        .as(
            "float reduceLanes leaves the addition order to the JIT tier; use reduceAdd (#237)."
                + " Integer reductions found (exempt, exact in any order): %s",
            exactPerClass)
        .isEmpty();
  }

  @Test
  void detectorFlagsAFloatReduction() {
    assertThat(scan(parse(FloatReductionFixture.class)).violations())
        .singleElement()
        .asString()
        .contains("FloatReductionFixture#sum")
        .contains("FloatVector.reduceLanes");
  }

  @Test
  void detectorFlagsAFloatReductionMethodReference() {
    assertThat(scan(parse(FloatReductionReferenceFixture.class)).violations())
        .singleElement()
        .asString()
        .contains("FloatReductionReferenceFixture references (method reference or handle)")
        .contains("FloatVector.reduceLanes");
  }

  @Test
  void detectorExemptsIntegerReductionsAndAcceptsFixedOrderLaneReads() {
    Scan scan = scan(parse(ExactReductionFixture.class));
    assertThat(scan.violations()).isEmpty();
    assertThat(scan.exact()).isEqualTo(3);
  }

  private record Scan(List<String> violations, int exact) {}

  static Scan scan(ClassModel model) {
    String owner = model.thisClass().asInternalName().replace('/', '.');
    List<String> violations = new ArrayList<>();
    int exact = 0;
    for (MethodModel method : model.methods()) {
      CodeModel code = method.code().orElse(null);
      if (code == null) continue;
      for (var element : code) {
        if (!(element instanceof InvokeInstruction invoke)) continue;
        String target = invoke.owner().asInternalName();
        if (!target.startsWith(VECTOR_PACKAGE)
            || !invoke.name().stringValue().startsWith("reduceLanes")) {
          continue;
        }
        if (EXACT_OWNERS.contains(target)) {
          exact++;
        } else {
          violations.add(
              owner
                  + "#"
                  + method.methodName().stringValue()
                  + method.methodType().stringValue()
                  + " calls "
                  + target.substring(VECTOR_PACKAGE.length())
                  + "."
                  + invoke.name().stringValue());
        }
      }
    }
    // Method references and method handles (FloatVector::reduceLanes) reach the target through an
    // invokedynamic bootstrap argument, not an invoke instruction. Every such use still needs a
    // member reference in the constant pool, so the pool is checked as well.
    Set<String> invoked = new TreeSet<>();
    for (String violation : violations)
      invoked.add(violation.substring(violation.indexOf(" calls ")));
    for (PoolEntry entry : model.constantPool()) {
      if (!(entry instanceof MemberRefEntry member)) continue;
      String target = member.owner().asInternalName();
      if (!target.startsWith(VECTOR_PACKAGE)
          || !member.name().stringValue().startsWith("reduceLanes")
          || EXACT_OWNERS.contains(target)) {
        continue;
      }
      String call =
          " calls " + target.substring(VECTOR_PACKAGE.length()) + "." + member.name().stringValue();
      if (invoked.add(call)) {
        violations.add(owner + " references (method reference or handle)" + call);
      }
    }
    return new Scan(violations, exact);
  }

  private static Path mainClassesRoot() throws URISyntaxException {
    Path location =
        Path.of(
            PanamaVectorUtilSupport.class
                .getProtectionDomain()
                .getCodeSource()
                .getLocation()
                .toURI());
    assertThat(Files.isDirectory(location))
        .as("vectors-core main classes must be a directory on the test classpath: %s", location)
        .isTrue();
    return location;
  }

  private static ClassModel parse(Class<?> type) {
    String resource = type.getName().substring(type.getPackageName().length() + 1) + ".class";
    try (InputStream in = type.getResourceAsStream(resource)) {
      assertThat(in).as(resource).isNotNull();
      return ClassFile.of().parse(in.readAllBytes());
    } catch (IOException exception) {
      throw new UncheckedIOException(exception);
    }
  }

  static final class FloatReductionFixture {
    private FloatReductionFixture() {}

    static float sum(FloatVector vector) {
      return vector.reduceLanes(VectorOperators.ADD);
    }
  }

  static final class FloatReductionReferenceFixture {
    private FloatReductionReferenceFixture() {}

    static float sum(FloatVector vector) {
      BiFunction<FloatVector, VectorOperators.Associative, Float> reduce = FloatVector::reduceLanes;
      return reduce.apply(vector, VectorOperators.ADD);
    }
  }

  static final class ExactReductionFixture {
    private ExactReductionFixture() {}

    static long sums(IntVector ints, LongVector longs, ShortVector shorts) {
      return ints.reduceLanes(VectorOperators.ADD)
          + longs.reduceLanes(VectorOperators.ADD)
          + shorts.reduceLanes(VectorOperators.ADD);
    }

    static float fixedOrder(FloatVector vector) {
      return (vector.lane(0) + vector.lane(1)) + (vector.lane(2) + vector.lane(3));
    }
  }
}

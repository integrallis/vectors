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
import java.lang.classfile.Opcode;
import java.lang.classfile.constantpool.MemberRefEntry;
import java.lang.classfile.constantpool.MethodHandleEntry;
import java.lang.classfile.constantpool.PoolEntry;
import java.lang.classfile.instruction.InvokeDynamicInstruction;
import java.lang.classfile.instruction.InvokeInstruction;
import java.lang.reflect.AccessFlag;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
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
 * Structural rules for the order of float lane sums (#237).
 *
 * <p>A float {@code reduceLanes(ADD)} leaves the addition order to the compiler: the interpreter
 * and C1 sum lanes in sequence, C2 uses a tree, so one unchanged vector pair can score one ULP
 * apart on its first and later calls. The default {@link PanamaVectorUtilSupport} kernels accept
 * that for speed. {@link DeterministicPanamaVectorUtilSupport}, selected by {@code
 * -Dvectors.deterministicScores=true}, must not:
 *
 * <ol>
 *   <li>No main class other than {@code PanamaVectorUtilSupport} (the default fast path, pinned to
 *       main's code by {@code DefaultScoreKernelsMatchMainTest}) may contain a float {@code
 *       reduceLanes} at all, as a call, a method reference or a method handle.
 *   <li>No public method of the deterministic provider may reach one. Calls are followed through
 *       the deterministic class, the default class it extends, the interface's default methods,
 *       {@code super} calls, private helpers and lambdas, with virtual calls resolved the way the
 *       JVM dispatches them for a deterministic instance. A score method that is added to the
 *       default provider later without a deterministic override fails here.
 * </ol>
 *
 * <p>Integer reductions are exempt by type, not by a list of call sites: {@code IntVector}, {@code
 * LongVector}, {@code ShortVector} and {@code ByteVector} addition is associative modulo 2^n, so
 * every order returns identical bits. A call through the untyped {@code Vector} interface is
 * refused, because its element type cannot be proven integral from the bytecode. The detectors are
 * tested against fixtures, so a green run cannot mean "the scan never looked".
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

  private static final String DEFAULT_KERNELS = internalName(PanamaVectorUtilSupport.class);

  @Test
  void noMainClassButTheDefaultKernelsContainsAFloatReduceLanes() throws Exception {
    List<String> violations = new ArrayList<>();
    TreeMap<String, Integer> exactPerClass = new TreeMap<>();
    int defaultKernelFloatSites = 0;
    for (ClassModel model : mainClasses()) {
      Scan scan = scan(model);
      if (model.thisClass().asInternalName().equals(DEFAULT_KERNELS)) {
        defaultKernelFloatSites = scan.violations().size();
      } else {
        violations.addAll(scan.violations());
      }
      if (scan.exact() > 0) exactPerClass.put(model.thisClass().asInternalName(), scan.exact());
    }
    // Observability: the scan must reach both the exempt integer sums and the default kernels.
    assertThat(exactPerClass).containsKey(DEFAULT_KERNELS);
    assertThat(defaultKernelFloatSites)
        .as("the default kernels keep main's unordered float reductions")
        .isPositive();
    assertThat(violations)
        .as(
            "float reduceLanes outside the default kernels; integer sums found (exempt): %s",
            exactPerClass)
        .isEmpty();
  }

  @Test
  void noPublicMethodOfTheDeterministicProviderReachesAFloatReduceLanes() throws Exception {
    Map<String, List<ClassModel>> chains = providerChains();
    String deterministic = internalName(DeterministicPanamaVectorUtilSupport.class);
    Reachability result = reachability(deterministic, chains);
    assertThat(result.entryPoints())
        .as("public score methods followed")
        .contains("cosine(Ljava/lang/foreign/MemorySegment;Ljava/lang/foreign/MemorySegment;I)F")
        .hasSizeGreaterThan(90);
    assertThat(result.violations())
        .as("deterministic provider paths reaching a float reduceLanes (replace the entry point)")
        .isEmpty();
    // The same walk from the default kernels must find the paths the replacements close.
    assertThat(reachability(DEFAULT_KERNELS, chains).violations()).isNotEmpty();
  }

  @Test
  void theDeterministicProviderDeclaresEveryMethodTheDefaultKernelsImplement() throws Exception {
    Map<String, ClassModel> byName = byName();
    Set<String> api = new TreeSet<>();
    for (MethodModel method : byName.get(internalName(VectorUtilSupport.class)).methods()) {
      if (!method.flags().has(AccessFlag.STATIC)) api.add(signature(method));
    }
    Set<String> declared = new HashSet<>();
    for (MethodModel method :
        byName.get(internalName(DeterministicPanamaVectorUtilSupport.class)).methods()) {
      declared.add(signature(method));
    }
    Set<String> missing = new TreeSet<>();
    for (MethodModel method : byName.get(DEFAULT_KERNELS).methods()) {
      String signature = signature(method);
      if (api.contains(signature) && !declared.contains(signature)) missing.add(signature);
    }
    // A missing method would silently run the interface's default body instead of the kernel.
    assertThat(missing)
        .as("default-kernel methods the deterministic provider neither replaces nor delegates")
        .isEmpty();
  }

  private static Map<String, ClassModel> byName() throws Exception {
    Map<String, ClassModel> byName = new HashMap<>();
    for (ClassModel model : mainClasses()) byName.put(model.thisClass().asInternalName(), model);
    return byName;
  }

  private static Map<String, List<ClassModel>> providerChains() throws Exception {
    Map<String, ClassModel> byName = byName();
    String deterministic = internalName(DeterministicPanamaVectorUtilSupport.class);
    ClassModel api = byName.get(internalName(VectorUtilSupport.class));
    return Map.of(
        deterministic, List.of(byName.get(deterministic), api),
        DEFAULT_KERNELS, List.of(byName.get(DEFAULT_KERNELS), api));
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

  @Test
  void reachabilityFollowsDelegatesHelpersAndLambdas() {
    String wrapper = internalName(DelegatingFixture.class);
    Map<String, List<ClassModel>> chains =
        Map.of(
            wrapper,
            List.of(parse(DelegatingFixture.class)),
            internalName(DefaultKernelsFixture.class),
            List.of(parse(DefaultKernelsFixture.class)));
    Reachability result = reachability(wrapper, chains);
    // score() is replaced, so only the delegated inherited() and lambda() paths remain.
    assertThat(result.violations())
        .hasSize(2)
        .anySatisfy(path -> assertThat(path).startsWith("inherited()F").contains("helper"))
        .anySatisfy(path -> assertThat(path).startsWith("lambda()F").contains("lambda$"));
  }

  // --- detectors ---

  private record Scan(List<String> violations, int exact) {}

  private static boolean isReduction(String owner, String name) {
    return owner.startsWith(VECTOR_PACKAGE) && name.startsWith("reduceLanes");
  }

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
        if (!isReduction(target, invoke.name().stringValue())) continue;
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
      if (!isReduction(target, member.name().stringValue()) || EXACT_OWNERS.contains(target)) {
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

  private record Reachability(Set<String> entryPoints, List<String> violations) {}

  /**
   * Walks every public instance method an instance of {@code receiver} exposes, and reports each
   * entry point with a path to a float {@code reduceLanes}. {@code chains} gives, per receiver
   * class, its dispatch order (the class, then the interfaces whose default bodies it inherits). A
   * virtual or interface call whose method reference names a class with its own chain (the
   * default-kernels delegate) dispatches on that chain; any other is a call on {@code this} and
   * dispatches on the caller's chain. Static and special calls resolve exactly.
   */
  static Reachability reachability(String receiver, Map<String, List<ClassModel>> chains) {
    Map<String, Map<String, MethodModel>> declared = new HashMap<>();
    for (List<ClassModel> chain : chains.values()) {
      for (ClassModel model : chain) {
        Map<String, MethodModel> methods = new HashMap<>();
        for (MethodModel method : model.methods()) methods.put(signature(method), method);
        declared.put(model.thisClass().asInternalName(), methods);
      }
    }
    Set<String> entryPoints = new TreeSet<>();
    for (ClassModel model : chains.get(receiver)) {
      for (MethodModel method : model.methods()) {
        Set<AccessFlag> flags = method.flags().flags();
        if (flags.contains(AccessFlag.PUBLIC) && !flags.contains(AccessFlag.STATIC)) {
          entryPoints.add(signature(method));
        }
      }
    }
    List<String> violations = new ArrayList<>();
    for (String entry : entryPoints) {
      String start = dispatch(declared, chains.get(receiver), entry);
      String path =
          start == null ? null : pathToReduction(declared, chains, receiver + "|" + start);
      if (path != null) violations.add(entry + " -> " + path);
    }
    return new Reachability(entryPoints, violations);
  }

  private static String signature(MethodModel method) {
    return method.methodName().stringValue() + method.methodType().stringValue();
  }

  /** First declaration with a body along {@code chain}, as {@code owner#signature}, or null. */
  private static String dispatch(
      Map<String, Map<String, MethodModel>> declared, List<ClassModel> chain, String signature) {
    for (ClassModel model : chain) {
      String owner = model.thisClass().asInternalName();
      MethodModel method = declared.get(owner).get(signature);
      if (method != null && method.code().isPresent()) return owner + "#" + signature;
    }
    return null;
  }

  private static String exact(
      Map<String, Map<String, MethodModel>> declared, String owner, String signature) {
    Map<String, MethodModel> methods = declared.get(owner);
    if (methods == null || !methods.containsKey(signature)) return null;
    return methods.get(signature).code().isPresent() ? owner + "#" + signature : null;
  }

  /**
   * Breadth-first search from {@code start}, a node {@code receiver|owner#signature} (the method
   * run with an instance of {@code receiver} as {@code this}); returns the path to a float sum, or
   * null.
   */
  private static String pathToReduction(
      Map<String, Map<String, MethodModel>> declared,
      Map<String, List<ClassModel>> chains,
      String start) {
    Map<String, String> parent = new HashMap<>();
    Set<String> seen = new HashSet<>();
    ArrayDeque<String> queue = new ArrayDeque<>();
    queue.add(start);
    seen.add(start);
    while (!queue.isEmpty()) {
      String node = queue.poll();
      String self = node.substring(0, node.indexOf('|'));
      String current = node.substring(node.indexOf('|') + 1);
      int hash = current.indexOf('#');
      MethodModel method =
          declared.get(current.substring(0, hash)).get(current.substring(hash + 1));
      for (var element : method.code().orElseThrow()) {
        List<String> targets = new ArrayList<>();
        if (element instanceof InvokeInstruction invoke) {
          String owner = invoke.owner().asInternalName();
          String name = invoke.name().stringValue();
          if (isReduction(owner, name) && !EXACT_OWNERS.contains(owner)) {
            return describe(parent, node) + " -> " + owner + "." + name;
          }
          String signature = name + invoke.type().stringValue();
          if (declared.containsKey(owner)) {
            Opcode op = invoke.opcode();
            if (op == Opcode.INVOKEVIRTUAL || op == Opcode.INVOKEINTERFACE) {
              String next = chains.containsKey(owner) ? owner : self;
              String target = dispatch(declared, chains.get(next), signature);
              if (target != null) targets.add(next + "|" + target);
            } else {
              String target = exact(declared, owner, signature);
              if (target != null) targets.add(self + "|" + target);
            }
          }
        } else if (element instanceof InvokeDynamicInstruction indy) {
          for (var argument : indy.invokedynamic().bootstrap().arguments()) {
            if (argument instanceof MethodHandleEntry handle) {
              MemberRefEntry member = handle.reference();
              String owner = member.owner().asInternalName();
              if (isReduction(owner, member.name().stringValue())
                  && !EXACT_OWNERS.contains(owner)) {
                return describe(parent, node) + " -> handle " + owner;
              }
              String target =
                  exact(declared, owner, member.name().stringValue() + member.type().stringValue());
              if (target != null) targets.add(self + "|" + target);
            }
          }
        }
        for (String target : targets) {
          if (seen.add(target)) {
            parent.put(target, node);
            queue.add(target);
          }
        }
      }
    }
    return null;
  }

  private static String describe(Map<String, String> parent, String node) {
    List<String> path = new ArrayList<>();
    for (String at = node; at != null; at = parent.get(at)) {
      path.add(0, at.substring(at.indexOf('|') + 1));
    }
    return String.join(" -> ", path);
  }

  // --- class access ---

  private static String internalName(Class<?> type) {
    return type.getName().replace('.', '/');
  }

  private static List<ClassModel> mainClasses() throws IOException, URISyntaxException {
    Path root =
        Path.of(
            PanamaVectorUtilSupport.class
                .getProtectionDomain()
                .getCodeSource()
                .getLocation()
                .toURI());
    assertThat(Files.isDirectory(root))
        .as("vectors-core main classes must be a directory on the test classpath: %s", root)
        .isTrue();
    List<ClassModel> models = new ArrayList<>();
    try (Stream<Path> files = Files.walk(root)) {
      for (Path file : files.filter(path -> path.toString().endsWith(".class")).toList()) {
        models.add(ClassFile.of().parse(Files.readAllBytes(file)));
      }
    }
    return models;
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

  // --- fixtures ---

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

  /** Stands in for the default kernels: three unordered paths. */
  static final class DefaultKernelsFixture {
    static FloatVector vector = FloatVector.zero(FloatVector.SPECIES_128);

    public float score() {
      return vector.reduceLanes(VectorOperators.ADD);
    }

    public float inherited() {
      return helper();
    }

    private float helper() {
      return vector.reduceLanes(VectorOperators.ADD);
    }

    public float lambda() {
      java.util.function.Supplier<Float> sum = () -> vector.reduceLanes(VectorOperators.ADD);
      return sum.get();
    }
  }

  /** Stands in for the deterministic provider: it replaces score() only and delegates the rest. */
  static final class DelegatingFixture {
    private final DefaultKernelsFixture defaults = new DefaultKernelsFixture();

    public float score() {
      return DefaultKernelsFixture.vector.lane(0) + DefaultKernelsFixture.vector.lane(1);
    }

    public float inherited() {
      return defaults.inherited();
    }

    public float lambda() {
      return defaults.lambda();
    }
  }
}

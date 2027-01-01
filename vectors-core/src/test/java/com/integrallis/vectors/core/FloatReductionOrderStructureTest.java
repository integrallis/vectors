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
import java.lang.classfile.instruction.ConstantInstruction;
import java.lang.classfile.instruction.FieldInstruction;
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
 *   <li>No public method of the deterministic provider may reach one. Calls are followed into every
 *       vectors-core main class: static and special calls exactly, a virtual call to the selected
 *       method or any override, an interface call to <em>every</em> implementation (the receiver's
 *       class is not in the bytecode, so an interface-typed delegate counts as possibly the default
 *       kernels), and lambdas through their method handles. A virtual or interface call whose owner
 *       is a JDK type ({@code Function.apply}, {@code Number.floatValue}) resolves to every
 *       vectors-core class that implements or extends that type. Constructing a vectors-core class
 *       makes every method it overrides from a JDK supertype reachable, because JDK code may call
 *       it ({@code Runnable.run} handed to an executor). A score method added to the default
 *       provider later and merely delegated fails here, and so does a detour through a third class
 *       or a named JDK-interface implementation.
 *   <li>The deterministic provider declares every interface method the default kernels implement,
 *       so none silently falls back to an interface default body.
 * </ol>
 *
 * <p>Integer reductions are exempt by type, not by a list of call sites: {@code IntVector}, {@code
 * LongVector}, {@code ShortVector} and {@code ByteVector} addition is associative modulo 2^n, so
 * every order returns identical bits. A call through the untyped {@code Vector} interface is
 * refused, because its element type cannot be proven integral from the bytecode. The detectors are
 * tested against fixtures, so a green run cannot mean "the scan never looked".
 *
 * <p>Limits: this is bytecode analysis of vectors-core's own classes. A target reached through
 * reflection ({@code Method.invoke}) or a {@code MethodHandles.Lookup} given its name as a string
 * does not appear in the bytecode as a call or a method-handle constant, so no rule here can prove
 * its absence. The same holds for reflective instantiation, such as a class {@code ServiceLoader}
 * creates from {@code META-INF/services}: its constructor is never a visible call. JDK code is not
 * analysed: a vectors-core object is assumed to be called back by the JDK only through JDK
 * supertype methods, and only if it is constructed somewhere the walk reaches. Native code is not
 * analysed. The deterministic provider must not use reflection or named lookups; a green run does
 * not show that it does not.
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
    Universe universe = new Universe(mainClasses());
    String deterministic = internalName(DeterministicPanamaVectorUtilSupport.class);
    Reachability result = reachability(universe, deterministic);
    assertThat(result.entryPoints())
        .as("public score methods followed")
        .contains("cosine(Ljava/lang/foreign/MemorySegment;Ljava/lang/foreign/MemorySegment;I)F")
        .hasSizeGreaterThan(90);
    assertThat(result.violations())
        .as("deterministic provider paths reaching a float reduceLanes (replace the entry point)")
        .isEmpty();
    // The same walk from the default kernels must find the paths the replacements close.
    assertThat(reachability(universe, DEFAULT_KERNELS).violations()).isNotEmpty();
  }

  @Test
  void theDeterministicProviderDeclaresEveryMethodTheDefaultKernelsImplement() throws Exception {
    Universe universe = new Universe(mainClasses());
    Set<String> api = new TreeSet<>();
    for (MethodModel method : universe.model(internalName(VectorUtilSupport.class)).methods()) {
      if (!method.flags().has(AccessFlag.STATIC)) api.add(signature(method));
    }
    Set<String> declared = new HashSet<>();
    for (MethodModel method :
        universe.model(internalName(DeterministicPanamaVectorUtilSupport.class)).methods()) {
      declared.add(signature(method));
    }
    Set<String> missing = new TreeSet<>();
    for (MethodModel method : universe.model(DEFAULT_KERNELS).methods()) {
      String signature = signature(method);
      if (api.contains(signature) && !declared.contains(signature)) missing.add(signature);
    }
    // A missing method would silently run the interface's default body instead of the kernel.
    assertThat(missing)
        .as("default-kernel methods the deterministic provider neither replaces nor delegates")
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

  @Test
  void reachabilityFollowsDelegatesHelpersAndLambdas() {
    Universe universe =
        new Universe(List.of(parse(DelegatingFixture.class), parse(DefaultKernelsFixture.class)));
    Reachability result = reachability(universe, internalName(DelegatingFixture.class));
    // score() is replaced, so only the delegated inherited() and lambda() paths remain.
    assertThat(result.violations())
        .hasSize(2)
        .anySatisfy(path -> assertThat(path).startsWith("inherited()F").contains("helper"))
        .anySatisfy(path -> assertThat(path).startsWith("lambda()F").contains("lambda$"));
  }

  @Test
  void reachabilityFollowsAThirdClassThatConstructsTheDefaultKernels() {
    Universe universe =
        new Universe(
            List.of(
                parse(ThirdClassFixture.class),
                parse(ThirdClassHelper.class),
                parse(DefaultKernelsFixture.class)));
    assertThat(reachability(universe, internalName(ThirdClassFixture.class)).violations())
        .singleElement()
        .asString()
        .startsWith("score()F")
        .contains("ThirdClassHelper")
        .contains("DefaultKernelsFixture#score");
  }

  @Test
  void reachabilityFollowsAMethodReferenceCapturedAtConstructionAndCalledLater() {
    // #283: the handle is captured in the constructor and invoked through a JDK interface.
    Universe universe =
        new Universe(
            List.of(parse(FunctionFieldFixture.class), parse(DefaultKernelsFixture.class)));
    assertThat(reachability(universe, internalName(FunctionFieldFixture.class)).violations())
        .singleElement()
        .asString()
        .contains("DefaultKernelsFixture#score");
  }

  @Test
  void reachabilityFollowsANamedJdkInterfaceImplementationHeldInAField() {
    // #287 review: a named class implements java.util.function.Function; the call site's owner is
    // the JDK interface, so it must resolve to every vectors-core implementation of it.
    Universe universe =
        new Universe(
            List.of(
                parse(NamedTaskFieldFixture.class),
                parse(UnorderedTask.class),
                parse(DefaultKernelsFixture.class)));
    assertThat(reachability(universe, internalName(NamedTaskFieldFixture.class)).violations())
        .anySatisfy(
            path ->
                assertThat(path)
                    .startsWith("score()F")
                    .contains("UnorderedTask#apply")
                    .contains("DefaultKernelsFixture#score"));
  }

  @Test
  void reachabilityFollowsAnOverrideOfAJdkSuperclassMethod() {
    Universe universe =
        new Universe(
            List.of(
                parse(JdkSuperclassFixture.class),
                parse(UnorderedNumber.class),
                parse(DefaultKernelsFixture.class)));
    assertThat(reachability(universe, internalName(JdkSuperclassFixture.class)).violations())
        .anySatisfy(
            path ->
                assertThat(path)
                    .startsWith("score()F")
                    .contains("UnorderedNumber#floatValue")
                    .contains("DefaultKernelsFixture#score"));
  }

  @Test
  void reachabilityFollowsAnObjectThatEscapesIntoJdkCode() {
    // The JDK, not vectors-core, calls run(): constructing the Runnable makes run() reachable.
    Universe universe =
        new Universe(
            List.of(
                parse(EscapingFixture.class),
                parse(UnorderedRunnable.class),
                parse(DefaultKernelsFixture.class)));
    assertThat(reachability(universe, internalName(EscapingFixture.class)).violations())
        .anySatisfy(
            path ->
                assertThat(path)
                    .startsWith("score()F")
                    .contains("UnorderedRunnable#run")
                    .contains("DefaultKernelsFixture#score"));
  }

  @Test
  void reachabilityEntersAClassWhoseStaticFieldIsRead() throws Exception {
    // #287 review M8: the comparator is built in another class's <clinit>, reached only by
    // getstatic, and handed to Arrays.sort.
    Universe universe =
        new Universe(
            List.of(
                parse(StaticHolderFixture.class),
                parse(ComparatorHolder.class),
                parse(UnorderedComparator.class),
                parse(DefaultKernelsFixture.class)));
    assertThat(reachability(universe, internalName(StaticHolderFixture.class)).violations())
        .anySatisfy(
            path ->
                assertThat(path)
                    .startsWith("score()F")
                    .contains("ComparatorHolder#<clinit>")
                    .contains("UnorderedComparator#compare"));
  }

  @Test
  void reachabilityEntersAnEnumWhoseConstantBodyImplementsAJdkInterface() throws Exception {
    // #287 review M3: an enum constant body implementing Supplier, passed to Stream.generate.
    Class<?> body = Class.forName(SneakySupplier.class.getName() + "$1");
    Universe universe =
        new Universe(
            List.of(
                parse(EnumConstantFixture.class),
                parse(SneakySupplier.class),
                parse(body),
                parse(DefaultKernelsFixture.class)));
    assertThat(reachability(universe, internalName(EnumConstantFixture.class)).violations())
        .anySatisfy(
            path ->
                assertThat(path)
                    .startsWith("score()F")
                    .contains("SneakySupplier#<clinit>")
                    .contains("DefaultKernelsFixture#score"));
  }

  @Test
  void reachabilityFollowsAMethodReferenceCapturedInAStaticInitializer() {
    Universe universe =
        new Universe(
            List.of(parse(StaticFunctionFieldFixture.class), parse(DefaultKernelsFixture.class)));
    // Every entry point enters the class, so each one reaches the handle its <clinit> captures.
    assertThat(reachability(universe, internalName(StaticFunctionFieldFixture.class)).violations())
        .isNotEmpty()
        .allSatisfy(
            path -> assertThat(path).contains("<clinit>").contains("DefaultKernelsFixture#score"));
  }

  @Test
  void reachabilityResolvesAnInterfaceTypedDelegateToEveryImplementation() {
    Universe universe =
        new Universe(
            List.of(
                parse(InterfaceDelegateFixture.class),
                parse(ScoreApi.class),
                parse(ScoreApiKernels.class)));
    assertThat(reachability(universe, internalName(InterfaceDelegateFixture.class)).violations())
        .singleElement()
        .asString()
        .startsWith("score()F")
        .contains("ScoreApiKernels#score");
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

  /** Every class the walk may enter, with its superclass, interfaces and implementors. */
  static final class Universe {
    private final Map<String, ClassModel> models = new HashMap<>();
    private final Map<String, Map<String, MethodModel>> methods = new HashMap<>();

    Universe(List<ClassModel> classes) {
      for (ClassModel model : classes) {
        String name = model.thisClass().asInternalName();
        models.put(name, model);
        Map<String, MethodModel> byName = new HashMap<>();
        for (MethodModel method : model.methods()) byName.put(signature(method), method);
        methods.put(name, byName);
      }
    }

    ClassModel model(String name) {
      return models.get(name);
    }

    boolean contains(String name) {
      return models.containsKey(name);
    }

    MethodModel method(String node) {
      int hash = node.indexOf('#');
      return methods.get(node.substring(0, hash)).get(node.substring(hash + 1));
    }

    String superclass(String name) {
      return models.get(name).superclass().map(entry -> entry.asInternalName()).orElse(null);
    }

    private List<String> interfaces(String name) {
      return models.get(name).interfaces().stream().map(entry -> entry.asInternalName()).toList();
    }

    private boolean isInterface(String name) {
      return models.get(name).flags().has(AccessFlag.INTERFACE);
    }

    private boolean isAbstract(String name) {
      return models.get(name).flags().has(AccessFlag.ABSTRACT);
    }

    /** Declared body for {@code signature} exactly on {@code owner}, or null. */
    String exact(String owner, String signature) {
      Map<String, MethodModel> declared = methods.get(owner);
      if (declared == null) return null;
      MethodModel method = declared.get(signature);
      return method != null && method.code().isPresent() ? owner + "#" + signature : null;
    }

    /** JVM selection for a receiver of exact class {@code type}: class chain, then defaults. */
    String resolve(String type, String signature) {
      for (String at = type; at != null && contains(at); at = superclass(at)) {
        String found = exact(at, signature);
        if (found != null) return found;
      }
      ArrayDeque<String> pending = new ArrayDeque<>();
      for (String at = type; at != null && contains(at); at = superclass(at)) {
        pending.addAll(interfaces(at));
      }
      Set<String> seen = new HashSet<>();
      while (!pending.isEmpty()) {
        String next = pending.poll();
        if (!contains(next) || !seen.add(next)) continue;
        String found = exact(next, signature);
        if (found != null) return found;
        pending.addAll(interfaces(next));
      }
      return null;
    }

    private final Map<String, List<String>> subtypes = new HashMap<>();
    private final Map<String, List<String>> callbacks = new HashMap<>();

    /**
     * Methods of {@code type} that JDK code may call once an instance escapes to it: every method
     * that implements or overrides a public or protected instance method of a supertype outside the
     * universe ({@code Runnable.run}, {@code Comparator.compare}, {@code Object.hashCode}).
     * Constructing the class makes them reachable, since the call itself happens inside the JDK.
     */
    List<String> jdkCallbacks(String type) {
      return callbacks.computeIfAbsent(type, this::computeJdkCallbacks);
    }

    private List<String> computeJdkCallbacks(String type) {
      Set<String> signatures = new TreeSet<>();
      ArrayDeque<String> pending = new ArrayDeque<>(List.of(type));
      Set<String> seen = new HashSet<>();
      while (!pending.isEmpty()) {
        String at = pending.poll();
        if (!seen.add(at)) continue;
        if (!contains(at)) {
          signatures.addAll(jdkInstanceSignatures(at));
          continue;
        }
        String parent = superclass(at);
        if (parent != null) pending.add(parent);
        pending.addAll(interfaces(at));
      }
      List<String> result = new ArrayList<>();
      for (String signature : signatures) {
        String found = resolve(type, signature);
        if (found != null) result.add(found);
      }
      return result;
    }

    /** Public and protected instance method signatures of a JDK type, by reflection. */
    private static Set<String> jdkInstanceSignatures(String internalName) {
      Set<String> result = new TreeSet<>();
      Class<?> type;
      try {
        type =
            Class.forName(internalName.replace('/', '.'), false, Universe.class.getClassLoader());
      } catch (ClassNotFoundException e) {
        throw new AssertionError("cannot load JDK supertype " + internalName, e);
      }
      for (Class<?> at = type; at != null; at = at.getSuperclass()) {
        for (java.lang.reflect.Method method : at.getDeclaredMethods()) {
          int modifiers = method.getModifiers();
          if (java.lang.reflect.Modifier.isStatic(modifiers)
              || java.lang.reflect.Modifier.isPrivate(modifiers)) {
            continue;
          }
          result.add(
              method.getName()
                  + java.lang.invoke.MethodType.methodType(
                          method.getReturnType(), method.getParameterTypes())
                      .toMethodDescriptorString());
        }
      }
      for (Class<?> at = type; at != null; at = at.getSuperclass()) {
        for (Class<?> face : at.getInterfaces()) {
          result.addAll(jdkInstanceSignatures(face.getName().replace('.', '/')));
        }
      }
      return result;
    }

    /** Concrete classes in the universe that are {@code type} or extend or implement it. */
    List<String> concreteSubtypes(String type) {
      return subtypes.computeIfAbsent(type, this::computeConcreteSubtypes);
    }

    private List<String> computeConcreteSubtypes(String type) {
      List<String> result = new ArrayList<>();
      for (String candidate : models.keySet()) {
        if (!isInterface(candidate) && !isAbstract(candidate) && isSubtype(candidate, type)) {
          result.add(candidate);
        }
      }
      return result;
    }

    private boolean isSubtype(String candidate, String type) {
      ArrayDeque<String> pending = new ArrayDeque<>(List.of(candidate));
      Set<String> seen = new HashSet<>();
      while (!pending.isEmpty()) {
        String at = pending.poll();
        if (at.equals(type)) return true;
        if (!contains(at) || !seen.add(at)) continue;
        String parent = superclass(at);
        if (parent != null) pending.add(parent);
        pending.addAll(interfaces(at));
      }
      return false;
    }

    /** Public instance signatures an instance of {@code type} answers. */
    Set<String> publicSignatures(String type) {
      Set<String> result = new TreeSet<>();
      ArrayDeque<String> pending = new ArrayDeque<>(List.of(type));
      Set<String> seen = new HashSet<>();
      while (!pending.isEmpty()) {
        String at = pending.poll();
        if (!contains(at) || !seen.add(at)) continue;
        for (MethodModel method : models.get(at).methods()) {
          Set<AccessFlag> flags = method.flags().flags();
          if (flags.contains(AccessFlag.PUBLIC) && !flags.contains(AccessFlag.STATIC)) {
            result.add(signature(method));
          }
        }
        String parent = superclass(at);
        if (parent != null) pending.add(parent);
        pending.addAll(interfaces(at));
      }
      result.removeIf(signature -> signature.startsWith("<"));
      return result;
    }

    /** Constructors and the static initializer declared by {@code type}: they always run. */
    Set<String> constructionSignatures(String type) {
      Set<String> result = new TreeSet<>();
      for (MethodModel method : models.get(type).methods()) {
        String signature = signature(method);
        if (signature.startsWith("<init>") || signature.startsWith("<clinit>"))
          result.add(signature);
      }
      return result;
    }
  }

  /**
   * Walks every public instance method an instance of {@code receiver} answers and reports each one
   * with a path to a float {@code reduceLanes}. Calls are followed into every class of the universe
   * (all vectors-core main classes in the real check). Static and special calls resolve exactly. A
   * virtual call on class {@code C} may reach {@code C}'s selected method or any override in a
   * subclass. An interface call may reach <em>every</em> concrete implementation in the universe:
   * the receiver's class is not visible in the bytecode, so a delegate held in an interface-typed
   * field is treated as possibly the default kernels.
   *
   * <p>A method handle (an {@code invokedynamic} bootstrap argument or an {@code ldc} constant) is
   * followed as a call from the method that creates it, wherever the resulting object is stored and
   * however it is invoked later (#283): a method reference captured into a JDK {@code Supplier}
   * field is reached through the code that captured it. So the receiver's constructors and static
   * initializer are entry points too, and entering any class also enters its static initializer.
   */
  static Reachability reachability(Universe universe, String receiver) {
    Set<String> entryPoints = new TreeSet<>(universe.publicSignatures(receiver));
    Set<String> construction = universe.constructionSignatures(receiver);
    entryPoints.addAll(construction);
    List<String> violations = new ArrayList<>();
    for (String entry : entryPoints) {
      String start =
          construction.contains(entry)
              ? universe.exact(receiver, entry)
              : universe.resolve(receiver, entry);
      String path = start == null ? null : pathToReduction(universe, start);
      if (path != null) violations.add(entry + " -> " + path);
    }
    return new Reachability(entryPoints, violations);
  }

  private static String signature(MethodModel method) {
    return method.methodName().stringValue() + method.methodType().stringValue();
  }

  /** Breadth-first search from {@code start}; returns the call path to a float sum, or null. */
  private static String pathToReduction(Universe universe, String start) {
    Map<String, String> parent = new HashMap<>();
    Set<String> seen = new HashSet<>();
    ArrayDeque<String> queue = new ArrayDeque<>();
    queue.add(start);
    seen.add(start);
    Set<String> entered = new HashSet<>();
    while (!queue.isEmpty()) {
      String node = queue.poll();
      String owningClass = node.substring(0, node.indexOf('#'));
      enter(universe, owningClass, node, entered, seen, parent, queue);
      for (var element : universe.method(node).code().orElseThrow()) {
        List<String> targets = new ArrayList<>();
        if (element instanceof FieldInstruction field
            && (field.opcode() == Opcode.GETSTATIC || field.opcode() == Opcode.PUTSTATIC)) {
          // A static field access initializes the owner: its <clinit> runs (#287 review, M3/M8).
          enter(universe, field.owner().asInternalName(), node, entered, seen, parent, queue);
        }
        if (element instanceof ConstantInstruction constant
            && constant.constantValue()
                instanceof java.lang.constant.DirectMethodHandleDesc handle) {
          String owner = handle.owner().descriptorString();
          owner = owner.substring(1, owner.length() - 1);
          if (isReduction(owner, handle.methodName()) && !EXACT_OWNERS.contains(owner)) {
            return describe(parent, node) + " -> handle " + owner;
          }
          targets.add(universe.exact(owner, handle.methodName() + handle.lookupDescriptor()));
        }
        if (element instanceof InvokeInstruction invoke) {
          String owner = invoke.owner().asInternalName();
          String name = invoke.name().stringValue();
          if (isReduction(owner, name) && !EXACT_OWNERS.contains(owner)) {
            return describe(parent, node) + " -> " + owner + "." + name;
          }
          String signature = name + invoke.type().stringValue();
          Opcode op = invoke.opcode();
          if (op == Opcode.INVOKEVIRTUAL || op == Opcode.INVOKEINTERFACE) {
            // The owner may be a JDK type (Function.apply, Number.floatValue): the receiver can
            // still be a vectors-core class that implements or extends it, so resolve to every one.
            for (String type : universe.concreteSubtypes(owner)) {
              targets.add(universe.resolve(type, signature));
            }
          } else if (universe.contains(owner)) {
            String found = universe.exact(owner, signature);
            targets.add(found != null ? found : universe.resolve(owner, signature));
            if (name.equals("<init>")) targets.addAll(universe.jdkCallbacks(owner));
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
              targets.add(
                  universe.exact(owner, member.name().stringValue() + member.type().stringValue()));
            }
          }
        }
        for (String target : targets) {
          if (target != null && seen.add(target)) {
            parent.put(target, node);
            queue.add(target);
          }
        }
      }
    }
    return null;
  }

  /**
   * Marks {@code type} initialized from {@code node}: its static initializer and those of its
   * universe superclasses run, and may build objects the JDK later calls back.
   */
  private static void enter(
      Universe universe,
      String type,
      String node,
      Set<String> entered,
      Set<String> seen,
      Map<String, String> parent,
      ArrayDeque<String> queue) {
    for (String at = type; at != null && universe.contains(at); at = universe.superclass(at)) {
      if (!entered.add(at)) return;
      String init = universe.exact(at, "<clinit>()V");
      if (init != null && seen.add(init)) {
        parent.put(init, node);
        queue.add(init);
      }
    }
  }

  private static String describe(Map<String, String> parent, String node) {
    List<String> path = new ArrayList<>();
    for (String at = node; at != null; at = parent.get(at)) path.add(0, at);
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

  /** Mutant (a): a third class constructs the default kernels. */
  static final class ThirdClassFixture {
    public float score() {
      return ThirdClassHelper.score();
    }
  }

  static final class ThirdClassHelper {
    private ThirdClassHelper() {}

    static float score() {
      return new DefaultKernelsFixture().score();
    }
  }

  /** Mutant (b): the delegate is held in an interface-typed field. */
  interface ScoreApi {
    float score();
  }

  static final class ScoreApiKernels implements ScoreApi {
    @Override
    public float score() {
      return DefaultKernelsFixture.vector.reduceLanes(VectorOperators.ADD);
    }
  }

  /** Mutant #283: a bound method reference stored in a JDK functional-interface field. */
  static final class FunctionFieldFixture {
    private final java.util.function.Supplier<Float> defaults = new DefaultKernelsFixture()::score;

    public float score() {
      return defaults.get();
    }
  }

  /** #287 review mutant: a named JDK-interface implementation that calls the default kernels. */
  static final class UnorderedTask implements java.util.function.Function<float[], Float> {
    @Override
    public Float apply(float[] ignored) {
      return new DefaultKernelsFixture().score();
    }
  }

  static final class NamedTaskFieldFixture {
    private final java.util.function.Function<float[], Float> task = new UnorderedTask();

    public float score() {
      return task.apply(new float[0]);
    }
  }

  /** Variant: a vectors-core override of a JDK superclass method, called through the JDK type. */
  @SuppressWarnings("serial")
  static final class UnorderedNumber extends Number {
    @Override
    public float floatValue() {
      return new DefaultKernelsFixture().score();
    }

    @Override
    public int intValue() {
      return 0;
    }

    @Override
    public long longValue() {
      return 0;
    }

    @Override
    public double doubleValue() {
      return 0;
    }
  }

  static final class JdkSuperclassFixture {
    private final Number value = new UnorderedNumber();

    public float score() {
      return value.floatValue();
    }
  }

  /** Variant: an instance handed to JDK code, which calls it. */
  static final class UnorderedRunnable implements Runnable {
    static float sink;

    @Override
    public void run() {
      sink = new DefaultKernelsFixture().score();
    }
  }

  static final class EscapingFixture {
    public float score() {
      java.util.concurrent.Executors.callable(new UnorderedRunnable());
      return 0f;
    }
  }

  /** #287 review M8: a comparator built in another class's static initializer. */
  static final class UnorderedComparator implements java.util.Comparator<Float> {
    @Override
    public int compare(Float a, Float b) {
      return Float.compare(new DefaultKernelsFixture().score() + a, b);
    }
  }

  static final class ComparatorHolder {
    static final java.util.Comparator<Float> CMP = new UnorderedComparator();
  }

  static final class StaticHolderFixture {
    public float score() {
      Float[] values = {2f, 1f};
      java.util.Arrays.sort(values, ComparatorHolder.CMP);
      return values[0];
    }
  }

  /** #287 review M3: an enum constant body implementing a JDK interface. */
  enum SneakySupplier implements java.util.function.Supplier<Float> {
    A {
      @Override
      public Float get() {
        return new DefaultKernelsFixture().score();
      }
    }
  }

  static final class EnumConstantFixture {
    public float score() {
      return java.util.stream.Stream.generate(SneakySupplier.A).findFirst().orElse(0f);
    }
  }

  /** The same, held in a static field initialized by {@code <clinit>}. */
  static final class StaticFunctionFieldFixture {
    private static final java.util.function.Supplier<Float> DEFAULTS =
        new DefaultKernelsFixture()::score;

    public float score() {
      return DEFAULTS.get();
    }
  }

  static final class InterfaceDelegateFixture implements ScoreApi {
    private final ScoreApi defaults = new ScoreApiKernels();

    @Override
    public float score() {
      return defaults.score();
    }
  }
}

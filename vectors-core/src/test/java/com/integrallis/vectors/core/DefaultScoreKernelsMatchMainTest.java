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
import java.lang.classfile.ClassFile;
import java.lang.classfile.ClassModel;
import java.lang.classfile.CodeElement;
import java.lang.classfile.Instruction;
import java.lang.classfile.Label;
import java.lang.classfile.MethodModel;
import java.lang.classfile.PseudoInstruction;
import java.lang.classfile.instruction.BranchInstruction;
import java.lang.classfile.instruction.ExceptionCatch;
import java.lang.classfile.instruction.InvokeInstruction;
import java.lang.classfile.instruction.LabelTarget;
import java.lang.classfile.instruction.LookupSwitchInstruction;
import java.lang.classfile.instruction.SwitchCase;
import java.lang.classfile.instruction.TableSwitchInstruction;
import java.lang.reflect.AccessFlag;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * The default Panama score kernels are main's code (#237).
 *
 * <p>The deterministic float sums are opt-in ({@code -Dvectors.deterministicScores=true}). The
 * default path must stay byte-for-byte the kernels of main 99ea9718; the opt-in provider wraps the
 * default class rather than extending it, so that class is unchanged down to its {@code final}.
 * Selection happens once, when the provider is constructed, and adds no branch inside a kernel.
 * This test pins every default method that the deterministic provider overrides, plus every private
 * or static helper those methods call, by a SHA-256 of its instruction listing (opcodes and
 * symbolic operands, labels numbered in order, line and local-variable tables ignored). The pins
 * were generated from main 99ea9718's compiled {@code PanamaVectorUtilSupport} by {@link #main}.
 * Methods the deterministic provider merely delegates are the default code by construction and are
 * not pinned.
 *
 * <p>A deliberate change to a default kernel must update the pin here and must review the
 * deterministic override that mirrors it.
 */
@Tag("unit")
class DefaultScoreKernelsMatchMainTest {

  /** Generated from main 99ea9718 with {@code main(path-to-PanamaVectorUtilSupport.class)}. */
  private static final Map<String, String> MAIN_99EA9718 =
      Map.ofEntries(
          Map.entry(
              "batchCosine([F[Ljava/lang/foreign/MemorySegment;I[FI)V",
              "8d97d3b8cc4bc39af95e476e18d026696a5b5babf35b19d8e52addbc97b03d47"),
          Map.entry(
              "batchCosine([F[[F[FI)V",
              "bb35944c5165bf7ace4923852917a1bba1b6439a2beb24e60250e5c244cba2b1"),
          Map.entry(
              "batchCosineWithQueryNorm([FLjava/lang/foreign/MemorySegment;[JIF[FI)V",
              "fd6f2f08cd703b7584126746e8a2ba6522daa872ca92b7af3ef8f78b7b36708b"),
          Map.entry(
              "cosine(Ljava/lang/foreign/MemorySegment;Ljava/lang/foreign/MemorySegment;I)F",
              "19b2833c4ebf1aa8327e41b33770789a8eba1bf3de238ac816ed327dd0350356"),
          Map.entry(
              "cosine([F[F)F", "681366d97f447edbf4c17be5850c0aad5685546639ed6596a2ba4c1d260deb21"),
          Map.entry(
              "cosineArrayRow([F[FFII)F",
              "b0d5cb0db06aed8ef6fe3ad6d135070e205911f50e12cf0e24d654dc079d336c"),
          Map.entry(
              "cosineBody1x([F[FI)[F",
              "573863a432faf1ae764b6ffdb60ab6abb90bf350344039ba7764b8c8f1ccb10b"),
          Map.entry(
              "cosineBody4x([F[FI)F",
              "10f7bc3c560de6a148c965c841a68804a4ddb8619ecf52d1494c5e5c2d94d9a7"),
          Map.entry(
              "cosineQueryNorm([F)F",
              "923f6d29e79d871d547d40d30edab4a0e8873091428c2838feb288dc5d43caaa"),
          Map.entry(
              "cosineSegRow([FLjava/lang/foreign/MemorySegment;FII)F",
              "5e78415e3838225fb282dc413c6e3c764159993e8bacd0cda82ff9a2fb32310a"),
          Map.entry(
              "cosineSegRowAtOffset([FLjava/lang/foreign/MemorySegment;JFII)F",
              "bd6e0976157d1f833bcdafb5574eabc453f65089b5f9b13c7984c9707e9e4373"),
          Map.entry(
              "cosineValue(FFF)F",
              "71c50017f0fd24c45f6e6dd24d8625cbf07f1486cd926eff790f3ac6bcb91f79"),
          Map.entry(
              "cosineWithNorms([F[FFF)F",
              "3bb09a0b142b7ac83444a2db5a6d188febc985d8d4ab49cfd4b27f87ed2e7b50"),
          Map.entry(
              "cosineWithQueryNorm(Ljava/lang/foreign/MemorySegment;Ljava/lang/foreign/MemorySegment;IF)F",
              "99c6d26036a7d325398950e23479c10dd764c3020f8a61bfb920bd06aad2ea4c"),
          Map.entry(
              "cosineWithQueryNorm([F[FF)F",
              "f70c2339e761a71ab276c85bb5fe57ecbd44052d752847996248d83ac8486604"),
          Map.entry(
              "dotArraySeg([FLjava/lang/foreign/MemorySegment;II)F",
              "23040f959172901f3f29bdac00abf57c8396e20b2f1866b5cf87554677d38c2c"),
          Map.entry(
              "dotProduct(Ljava/lang/foreign/MemorySegment;Ljava/lang/foreign/MemorySegment;I)F",
              "24e9e7bfb4ae0907dffed062687cad415280ce26354284dff8a04afe0602cf6f"),
          Map.entry(
              "finishCosine([F[FIFFF)F",
              "225901104866b704043ef3b93630e4108795bb40ad1281fca3f7d19671800aa7"),
          Map.entry(
              "fma(Ljdk/incubator/vector/FloatVector;Ljdk/incubator/vector/FloatVector;Ljdk/incubator/vector/FloatVector;)Ljdk/incubator/vector/FloatVector;",
              "c36fd4be10e795992d1f3c820705d917be9246aa1f7ad9bf571c1ccf7c9f1ffb"),
          Map.entry(
              "matVecDot([F[FII[F)V",
              "ef170d937c721ed1658344b91f3fe798ff08cfc93508334371835566e9b195b0"),
          Map.entry(
              "matVecDot([F[Ljava/lang/foreign/MemorySegment;I[FI)V",
              "a89f3b0bf8c2124e8f020723792d9f5687189d33edd63ba1376ef89c3cf799cc"),
          Map.entry(
              "matVecDot([F[[F[FI)V",
              "6237c1f22434f73eaced8f344fcfbf29385659fdb68d7d92551ee2b09de0c543"),
          Map.entry(
              "matVecSquaredL2([F[Ljava/lang/foreign/MemorySegment;I[FI)V",
              "0fd53161fdc943f3f59d84e24aa12f15c8fc772c646c05cbd24e3834efd32760"),
          Map.entry(
              "matVecSquaredL2([F[[F[FI)V",
              "a46025c97cf89c8a74c5d3067fcdfc01b4d792f255102d820bec30c08a30771e"),
          Map.entry(
              "reduceAdd(Ljdk/incubator/vector/FloatVector;)F",
              "2c83d9c21671045e381ec702724a9a5ce178f6405a5d6dfcc9b85a483cf6c10b"),
          Map.entry(
              "reduceFloatLanes(Ljdk/incubator/vector/FloatVector;)F",
              "6ea206d5666176b8a4dd74997a071fae240beb38d0aaa0fbc74b969d7e85c45f"),
          Map.entry(
              "squareDistance(Ljava/lang/foreign/MemorySegment;Ljava/lang/foreign/MemorySegment;I)F",
              "0eb6324e3810216ee80c772b43552df9ee18830e608c1c7a4b386cd090b0851f"),
          Map.entry(
              "squareDistance([FI[FII)F",
              "6d98ab06e7531eed938189575c051df066822741ef29b804734876099c253e43"),
          Map.entry(
              "squareDistance([F[F)F",
              "d36f31bd984a467b41636555a5522cc5e4ffb98d4b55335fa97c013847af4baf"),
          Map.entry(
              "squareDistanceBody([FI[FII)F",
              "0fd9f44330072dc3bd9a5a02b0450c081769a57e14ebb3fb096a666a3fbd439f"),
          Map.entry(
              "squaredL2ArraySeg([FLjava/lang/foreign/MemorySegment;II)F",
              "1c90325c1d27a8cb3c25953eda53031210b86349e5ace49639d826d3a7d1478e"),
          Map.entry(
              "sum([F)F", "150916b84a919626047a4d2b9e3ac188eb00c28fec56e42516c6fd6c88ae4d8a"));

  @Test
  void theDefaultProviderIsTheUnchangedPanamaClass() {
    if (!VectorizationProvider.isPanamaEnabled()) return; // forced-scalar lane: nothing to select
    assertThat(System.getProperty(PanamaVectorUtilSupportProvider.DETERMINISTIC_SCORES_PROPERTY))
        .as("this test JVM must run the default selection")
        .isNull();
    assertThat(VectorizationProvider.getInstance().getClass())
        .isSameAs(PanamaVectorUtilSupport.class);
  }

  @Test
  void everyDefaultKernelTheDeterministicProviderReplacesIsMainsCode() throws Exception {
    Map<String, String> actual =
        digests(
            parse(PanamaVectorUtilSupport.class),
            parse(DeterministicPanamaVectorUtilSupport.class));
    assertThat(actual).as("pinned default methods").hasSizeGreaterThan(20);
    assertThat(actual).isEqualTo(new TreeMap<>(MAIN_99EA9718));
  }

  /**
   * Prints the pin map for a compiled {@code PanamaVectorUtilSupport} (args[0]) given the current
   * deterministic class, for pasting into {@link #MAIN_99EA9718}.
   */
  public static void main(String[] args) throws Exception {
    ClassModel defaults = ClassFile.of().parse(Files.readAllBytes(Path.of(args[0])));
    for (var entry :
        digests(defaults, parse(DeterministicPanamaVectorUtilSupport.class)).entrySet()) {
      System.out.println(
          "          Map.entry(\"" + entry.getKey() + "\", \"" + entry.getValue() + "\"),");
    }
  }

  /**
   * Default methods the deterministic class overrides, closed over their private/static callees.
   */
  static Map<String, String> digests(ClassModel defaults, ClassModel deterministic)
      throws NoSuchAlgorithmException {
    String owner = defaults.thisClass().asInternalName();
    Map<String, MethodModel> methods = new HashMap<>();
    for (MethodModel method : defaults.methods()) methods.put(signature(method), method);
    ArrayDeque<String> queue = new ArrayDeque<>();
    for (MethodModel method : deterministic.methods()) {
      String signature = signature(method);
      if (!method.flags().has(AccessFlag.PRIVATE)
          && !method.flags().has(AccessFlag.STATIC)
          && !signature.startsWith("<")
          && methods.containsKey(signature)
          && !delegates(method, owner)) {
        queue.add(signature);
      }
    }
    Set<String> closed = new HashSet<>(queue);
    while (!queue.isEmpty()) {
      MethodModel method = methods.get(queue.poll());
      for (CodeElement element : method.code().orElseThrow()) {
        if (element instanceof InvokeInstruction invoke
            && invoke.owner().asInternalName().equals(owner)) {
          String callee = invoke.name().stringValue() + invoke.type().stringValue();
          MethodModel target = methods.get(callee);
          if (target != null
              && (target.flags().has(AccessFlag.PRIVATE) || target.flags().has(AccessFlag.STATIC))
              && closed.add(callee)) {
            queue.add(callee);
          }
        }
      }
    }
    Map<String, String> result = new TreeMap<>();
    for (String signature : closed) result.put(signature, digest(methods.get(signature)));
    return result;
  }

  /** True when the deterministic method only forwards to the default kernels' same method. */
  private static boolean delegates(MethodModel method, String defaultsOwner) {
    for (CodeElement element : method.code().orElseThrow()) {
      if (element instanceof InvokeInstruction invoke
          && invoke.owner().asInternalName().equals(defaultsOwner)
          && (invoke.name().stringValue() + invoke.type().stringValue())
              .equals(signature(method))) {
        return true;
      }
    }
    return false;
  }

  private static String signature(MethodModel method) {
    return method.methodName().stringValue() + method.methodType().stringValue();
  }

  /** SHA-256 of the instruction listing with labels renumbered in order of appearance. */
  static String digest(MethodModel method) throws NoSuchAlgorithmException {
    Map<Label, Integer> labels = new HashMap<>();
    StringBuilder listing = new StringBuilder();
    for (CodeElement element : method.code().orElseThrow()) {
      if (element instanceof LabelTarget target) {
        listing.append('L').append(label(labels, target.label())).append(":\n");
      } else if (element instanceof BranchInstruction branch) {
        listing.append(branch.opcode()).append(" L").append(label(labels, branch.target()));
        listing.append('\n');
      } else if (element instanceof TableSwitchInstruction table) {
        listing
            .append("TABLESWITCH ")
            .append(table.lowValue())
            .append(' ')
            .append(table.highValue());
        listing.append(" default L").append(label(labels, table.defaultTarget()));
        for (SwitchCase c : table.cases()) {
          listing.append(' ').append(c.caseValue()).append(":L").append(label(labels, c.target()));
        }
        listing.append('\n');
      } else if (element instanceof LookupSwitchInstruction lookup) {
        listing.append("LOOKUPSWITCH default L").append(label(labels, lookup.defaultTarget()));
        for (SwitchCase c : lookup.cases()) {
          listing.append(' ').append(c.caseValue()).append(":L").append(label(labels, c.target()));
        }
        listing.append('\n');
      } else if (element instanceof ExceptionCatch handler) {
        listing.append("CATCH L").append(label(labels, handler.tryStart()));
        listing.append(" L").append(label(labels, handler.tryEnd()));
        listing.append(" L").append(label(labels, handler.handler()));
        listing.append(' ').append(handler.catchType().map(t -> t.asInternalName()).orElse("*"));
        listing.append('\n');
      } else if (element instanceof Instruction instruction) {
        listing.append(instruction).append('\n');
      } else if (element instanceof PseudoInstruction) {
        // line numbers and local-variable tables are debug metadata, not code
      }
    }
    byte[] hash =
        MessageDigest.getInstance("SHA-256")
            .digest(listing.toString().getBytes(StandardCharsets.UTF_8));
    return HexFormat.of().formatHex(hash);
  }

  private static int label(Map<Label, Integer> labels, Label label) {
    return labels.computeIfAbsent(label, unused -> labels.size());
  }

  private static ClassModel parse(Class<?> type) throws IOException {
    String resource = type.getName().substring(type.getPackageName().length() + 1) + ".class";
    try (InputStream in = type.getResourceAsStream(resource)) {
      assertThat(in).as(resource).isNotNull();
      return ClassFile.of().parse(in.readAllBytes());
    }
  }
}

package com.integrallis.vectors.ivf;
import com.integrallis.vectors.core.SimilarityFunction;
import java.nio.file.Path;
public class HarmonyParityRepro {
  public static void main(String[] args) throws Exception {
    var data=HarmonyPayoff.read(Path.of(args[0]));
    var qs=HarmonyPayoff.read(Path.of(args[1]));
    try(var off=IvfIndex.build(data,null,SimilarityFunction.EUCLIDEAN,new IvfBuildParams(16,8,0,false,42,0));
        var on=HarmonyPayoff.withKeys(off,data,32)) {
      for(int p=0;p<3;p++) for(var q:qs) {
        var r=IvfSearchRequest.of(q,10,8);off.search(r);on.search(r);
      }
      var req=IvfSearchRequest.of(qs[11],10,8);
      for(int p=0;p<5;p++) {
        var a=off.search(req);var b=on.search(req);
        System.out.println("pass="+p+" off="+HarmonyPayoff.hits(a)+" on="+HarmonyPayoff.hits(b));
      }
    }
  }
}

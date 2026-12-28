package com.integrallis.vectors.ivf;
import com.integrallis.vectors.core.VectorUtil;
import java.nio.file.Path;
import java.util.*;
public class BatchPositionRepro {
  public static void main(String[] args) throws Exception {
    var data=HarmonyPayoff.read(Path.of(args[0]));var qs=HarmonyPayoff.read(Path.of(args[1]));
    float[] q=qs[11], row=data[9363];float[][] rows=new float[64][]; Arrays.fill(rows,row);
    float[] out=new float[64];
    for(int phase=0;phase<3;phase++) {
      var bits=new TreeSet<Integer>();
      for(int count=1;count<=64;count++) {
        VectorUtil.batchSquaredL2(q,rows,out,count);
        for(int i=0;i<count;i++) {bits.add(Float.floatToIntBits(out[i]));
          if(phase==0) System.out.println("phase="+phase+" count="+count+" pos="+i+" bits="+Float.floatToIntBits(out[i]));}
      }
      System.out.println("phase="+phase+" distinct="+bits);
      for(int warm=0;warm<500;warm++)for(int count=1;count<=64;count++)VectorUtil.batchSquaredL2(q,rows,out,count);
    }
  }
}

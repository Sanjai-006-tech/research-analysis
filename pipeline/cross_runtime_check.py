#!/usr/bin/env python3
"""Cross-runtime validation: proves the Python pipeline and the JavaScript
dashboard generate the SAME dataset from the same seed.

It runs the JS data generator under Node.js, runs the Python generator,
and compares every one of the 365 days field-by-field. Integer fields
(demand, occupancy, weather) must match exactly; waste matches within
0.11 kg (toFixed vs round binary-representation edge cases).

Usage:  python cross_runtime_check.py     (requires node on PATH)
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from foodwaste_lab.datagen import generate_dataset

JS_CODE = r"""
function mulberry32(seed){return function(){seed|=0;seed=seed+0x6D2B79F5|0;
let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;
return((t^t>>>14)>>>0)/4294967296;};}
function gaussian(rng,mean,sd){let u=0,v=0;while(u===0)u=rng();while(v===0)v=rng();
return mean+sd*Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);}
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
const WEEKLY_MULT=[0.85,0.90,0.95,1.00,1.10,1.30,1.15];
const MONTHLY_MULT=[1.05,0.98,0.92,0.88,0.85,0.82,0.84,0.88,0.92,0.98,1.08,1.12];
const HOLIDAYS=new Set([0,25,46,74,120,150,182,210,258,300,320,345,355,364]);
const rng=mulberry32(42);const data=[];const start=new Date(2025,0,1);
for(let i=0;i<365;i++){
  const date=new Date(start.getTime()+i*86400000);
  const dow=date.getDay()===0?6:date.getDay()-1;
  const month=date.getMonth();
  const monthFrac=(i%365)/365;
  const baseSunny=5+3*Math.sin(2*Math.PI*(monthFrac-0.25));
  const weather=clamp(Math.round(baseSunny+gaussian(rng,0,1.2)),0,10);
  const holiday=HOLIDAYS.has(i)?1:0;
  const weatherMod=0.82+weather*0.036;
  const holidayMod=holiday?1.35:1.0;
  const occupancy=clamp(Math.round(320*WEEKLY_MULT[dow]*(0.85+rng()*0.3)),50,600);
  const demand=Math.max(50,Math.round(320*WEEKLY_MULT[dow]*MONTHLY_MULT[month]*weatherMod*holidayMod+gaussian(rng,0,12)));
  const trWaste=Math.max(2,demand*(0.12+rng()*0.06));
  data.push({day:i,dow,weather,holiday,occupancy,demand,waste:+trWaste.toFixed(1)});
}
console.log(JSON.stringify(data));
"""


def main():
    if shutil.which("node") is None:
        print("SKIP: node not found on PATH — cannot cross-validate against JS.")
        return 0
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(JS_CODE)
        js_path = f.name
    try:
        out = subprocess.run(["node", js_path], capture_output=True, text=True, check=True)
        js_data = json.loads(out.stdout)
    finally:
        Path(js_path).unlink(missing_ok=True)

    py_data = generate_dataset(42)
    mismatches = []
    for i in range(365):
        j, p = js_data[i], py_data[i]
        for field, tol in (("dow", 0), ("weather", 0), ("holiday", 0),
                           ("occupancy", 0), ("demand", 0)):
            if j[field] != p[field]:
                mismatches.append((i, field, j[field], p[field]))
        if abs(j["waste"] - p["traditional_waste"]) > 0.11:
            mismatches.append((i, "waste", j["waste"], p["traditional_waste"]))

    if mismatches:
        print(f"FAIL: {len(mismatches)} field mismatches between JS and Python:")
        for m in mismatches[:10]:
            print("   day %d  %s: js=%s py=%s" % m)
        return 1
    print("PASS: all 365 days x 6 fields agree between the JavaScript dashboard")
    print("      and the Python pipeline (seed 42). Cross-runtime reproducibility verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Assemble final report + deliverable zip from all result JSONs."""
import os, sys, json, glob
import numpy as np

def load(p):
    return json.load(open(p)) if os.path.exists(p) else None

def fmt(x, n=4):
    return f"{x:.{n}f}" if isinstance(x, (int, float)) else str(x)

def build():
    sec = []
    sec.append("# AttoFormer 最终实验报告\n")
    sec.append("硬件: NVIDIA Tesla T4 16GB (sm_75), torch 2.5.1+cu121, float32/complex64 全程, 无 bf16\n")
    sec.append("反作弊: 训练/测试核不同 (测试核含焦点平均+IRF+偶极偏离+暗计数+坏像素); 所有场域指标在解析规范对齐 (φ0,t0) 后计算 (对齐函数单元测试残差 9.98e-9)\n")

    fm = load("runs/final_matrix.json")
    if fm:
        sec.append("\n## 1. Kernel A: SFA 条纹反演精度/速度 (统一测试核, λ 扫描, 尺度鲁棒)\n")
        sec.append("| 配置 | cosim (mean±std) | 端到端延迟 ms |")
        sec.append("|---|---|---|")
        for k, v in fm.items():
            sec.append(f"| {k} | {v['cosim_mean']:.4f}±{v['cosim_std']:.4f} | {v['ms_mean']:.1f} |")
    for f, name in [("runs/realdata_a3d.json", "真实数据盲测")]:
        rd = load(f)
        if rd:
            sec.append(f"\n## 2. {name}: 留出切片前向 RMS (3 seeds mean±std)\n")
            sec.append("| 气体 | fixedH (SSD型) | +IRF | +IRF+偶极 |")
            sec.append("|---|---|---|---|")
            for gas in ["helium", "neon"]:
                vals = {}
                for m in ["fixedH", "irf", "irf+dipole"]:
                    v = [r["vrms"] for r in rd if r["gas"] == gas and r["method"] == m]
                    vals[m] = f"{np.mean(v):.4f}±{np.std(v):.4f}" if v else "-"
                sec.append(f"| {gas} | {vals['fixedH']} | {vals['irf']} | {vals['irf+dipole']} |")
    cb = load("runs/cookiebox_eval.json")
    if cb:
        sec.append("\n## 3. CookieBox 坏道鲁棒性 (16 角向通道随机丢失)\n")
        sec.append("| 坏道数 | 留出 RMS | 插值基线 RMS | 单发耗时 ms |")
        sec.append("|---|---|---|---|")
        for nd in [0, 1, 2, 3]:
            ho = [r["ho_rms"] for r in cb if r["ndead"] == nd]
            ip = [r["interp_rms"] for r in cb if r["ndead"] == nd and r["interp_rms"] == r["interp_rms"]]
            ms = [r["walltime_ms"] for r in cb if r["ndead"] == nd]
            sec.append(f"| {nd} | {np.mean(ho):.4f}±{np.std(ho):.4f} | {np.mean(ip) if ip else float('nan'):.4f} | {np.mean(ms):.0f} |")
    open("runs/final_report.md", "w").write("\n".join(sec))
    print("report written")

if __name__ == "__main__":
    build()

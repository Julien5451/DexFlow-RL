#!/usr/bin/env python3
"""
Pure-Python + FFmpeg Showcase Builder for DexFlow-RL (Zero Python Dependencies).

Generates:
  1. <out_dir>/demo_dexflow_rl.mp4               (<60s project showcase video, 1280x720, H.264)
  2. <out_dir>/success_vs_failure_comparison.mp4 (~39s side-by-side Failure vs Success reel)
  3. <out_dir>/demo_preview.gif                  (640x360 lightweight autoplay preview for GitHub README)
  4. <out_dir>/fig_success_vs_failure_grid.png   (High-res 4-case annotated visual filmstrip)

Uses ffmpeg `textfile=...:expansion=none` so percent signs, colons, and math symbols render
100% verbatim with zero escaping glitches.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

BG_DARK = "0x0f172a"
CARD_BG = "0x1e293b"
ACCENT_BLUE = "0x38bdf8"
ACCENT_GREEN = "0x22c55e"
ACCENT_RED = "0xef4444"
ACCENT_AMBER = "0xf59e0b"
TEXT_WHITE = "0xf8fafc"
TEXT_MUTED = "0x94a3b8"


class TextHelper:
    """Writes drawtext strings to temp files and returns clean filter strings with expansion=none."""

    def __init__(self, tmp_dir: Path):
        self.tmp_dir = tmp_dir
        self.idx = 0

    def draw(self, text: str, x: int, y: int, size: int, color: str, bold: bool = False) -> str:
        self.idx += 1
        tf = self.tmp_dir / f"txt_{self.idx:04d}.txt"
        tf.write_text(text, encoding="utf-8")
        font = FONT_BOLD if bold else FONT_REG
        return (
            f"drawtext=fontfile={font}:textfile='{tf.as_posix()}':expansion=none:"
            f"fontcolor={color}:fontsize={size}:x={x}:y={y}"
        )


def run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-y", "-v", "error", *args]
    res = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\nCMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr}")


def make_title_card(
    th: TextHelper,
    out_path: Path,
    duration: float,
    kicker: str,
    title: str,
    subtitle: str,
    bullets: list[str],
    footer: str,
) -> None:
    vf_parts = [
        f"drawbox=x=0:y=0:w=1280:h=8:color={ACCENT_BLUE}:t=fill",
        f"drawbox=x=56:y=72:w=1168:h=568:color={CARD_BG}@0.95:t=fill",
        f"drawbox=x=56:y=72:w=1168:h=568:color=0x334155:t=2",
        th.draw(kicker, 96, 112, 18, ACCENT_BLUE, bold=True),
        th.draw(title, 96, 152, 34, TEXT_WHITE, bold=True),
        th.draw(subtitle, 96, 206, 18, TEXT_MUTED, bold=False),
        f"drawbox=x=96:y=248:w=1088:h=2:color=0x334155:t=fill",
    ]
    for idx, b in enumerate(bullets):
        y = 282 + idx * 66
        vf_parts.append(f"drawbox=x=96:y={y-8}:w=1088:h=48:color=0x0f172a:t=fill")
        vf_parts.append(f"drawbox=x=96:y={y-8}:w=5:h=48:color={ACCENT_BLUE}:t=fill")
        vf_parts.append(th.draw(b, 116, y + 6, 18, TEXT_WHITE, bold=True))
    vf_parts.append(th.draw(footer, 96, 666, 16, TEXT_MUTED, bold=False))

    run_ffmpeg([
        "-f", "lavfi", "-i", f"color=c={BG_DARK}:s=1280x720:r=24:d={duration:.2f}",
        "-vf", ",".join(vf_parts),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "20",
        str(out_path),
    ])


def make_side_by_side_scene(
    th: TextHelper,
    out_path: Path,
    left_vid: Path,
    left_start: float,
    left_dur: float,
    right_vid: Path,
    right_start: float,
    right_dur: float,
    out_dur: float,
    header_tag: str,
    header_title: str,
    left_label: str,
    left_sub: str,
    left_color: str,
    right_label: str,
    right_sub: str,
    right_color: str,
    footer_note: str,
) -> None:
    l_speed = left_dur / out_dur
    r_speed = right_dur / out_dur

    texts = ",".join([
        th.draw(header_tag, 38, 18, 16, ACCENT_BLUE, bold=True),
        th.draw(header_title, 38, 44, 24, TEXT_WHITE, bold=True),
        th.draw(left_label, 48, 108, 16, left_color, bold=True),
        th.draw(right_label, 664, 108, 16, right_color, bold=True),
        th.draw(left_sub, 52, 608, 14, TEXT_WHITE, bold=False),
        th.draw(right_sub, 664, 608, 14, TEXT_WHITE, bold=False),
        th.draw(footer_note, 52, 648, 16, ACCENT_AMBER, bold=True),
    ])

    fc = (
        f"color=c={BG_DARK}:s=1280x720:r=24:d={out_dur:.2f}[bg];"
        f"[0:v]trim=start={left_start:.2f}:duration={left_dur:.2f},setpts=(PTS-STARTPTS)/{l_speed:.4f},"
        f"fps=24,scale=584:438:flags=lanczos[lv];"
        f"[1:v]trim=start={right_start:.2f}:duration={right_dur:.2f},setpts=(PTS-STARTPTS)/{r_speed:.4f},"
        f"fps=24,scale=584:438:flags=lanczos[rv];"
        f"[bg]drawbox=x=0:y=0:w=1280:h=6:color={ACCENT_BLUE}:t=fill,"
        f"drawbox=x=36:y=94:w=592:h=488:color={CARD_BG}:t=fill,"
        f"drawbox=x=36:y=94:w=592:h=488:color={left_color}:t=3,"
        f"drawbox=x=652:y=94:w=592:h=488:color={CARD_BG}:t=fill,"
        f"drawbox=x=652:y=94:w=592:h=488:color={right_color}:t=3,"
        f"drawbox=x=36:y=594:w=1208:h=98:color={CARD_BG}:t=fill,"
        f"drawbox=x=36:y=594:w=6:h=98:color={ACCENT_BLUE}:t=fill[bg2];"
        f"[bg2][lv]overlay=x=40:y=140:shortest=1[tmp1];"
        f"[tmp1][rv]overlay=x=656:y=140:shortest=1[tmp2];"
        f"[tmp2]{texts}[v]"
    )
    run_ffmpeg([
        "-i", str(left_vid),
        "-i", str(right_vid),
        "-filter_complex", fc,
        "-map", "[v]",
        "-t", f"{out_dur:.2f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "21",
        str(out_path),
    ])


def make_clip_plus_scorecard_scene(
    th: TextHelper,
    out_path: Path,
    vid: Path,
    vid_start: float,
    vid_dur: float,
    out_dur: float,
    header_tag: str,
    header_title: str,
    left_label: str,
    left_color: str,
    card_title: str,
    card_rows: list[tuple[str, str, str]],
    footer_note: str,
) -> None:
    speed = vid_dur / out_dur
    card_cmds = [
        th.draw(card_title, 672, 112, 18, ACCENT_BLUE, bold=True),
        f"drawbox=x=672:y=144:w=552:h=2:color=0x334155:t=fill",
    ]
    for i, (k, v, col) in enumerate(card_rows):
        y = 162 + i * 96
        card_cmds.append(f"drawbox=x=672:y={y}:w=552:h=80:color=0x0f172a:t=fill")
        card_cmds.append(f"drawbox=x=672:y={y}:w=5:h=80:color={col}:t=fill")
        card_cmds.append(th.draw(k, 688, y + 12, 16, TEXT_WHITE, bold=True))
        card_cmds.append(th.draw(v, 688, y + 42, 14, col, bold=False))

    texts = ",".join([
        th.draw(header_tag, 38, 18, 16, ACCENT_BLUE, bold=True),
        th.draw(header_title, 38, 44, 24, TEXT_WHITE, bold=True),
        th.draw(left_label, 48, 108, 16, left_color, bold=True),
        *card_cmds,
        th.draw(footer_note, 52, 632, 16, ACCENT_AMBER, bold=True),
    ])

    fc = (
        f"color=c={BG_DARK}:s=1280x720:r=24:d={out_dur:.2f}[bg];"
        f"[0:v]trim=start={vid_start:.2f}:duration={vid_dur:.2f},setpts=(PTS-STARTPTS)/{speed:.4f},"
        f"fps=24,scale=584:438:flags=lanczos[lv];"
        f"[bg]drawbox=x=0:y=0:w=1280:h=6:color={ACCENT_BLUE}:t=fill,"
        f"drawbox=x=36:y=94:w=592:h=488:color={CARD_BG}:t=fill,"
        f"drawbox=x=36:y=94:w=592:h=488:color={left_color}:t=3,"
        f"drawbox=x=652:y=94:w=592:h=488:color={CARD_BG}:t=fill,"
        f"drawbox=x=652:y=94:w=592:h=488:color=0x334155:t=2,"
        f"drawbox=x=36:y=594:w=1208:h=98:color={CARD_BG}:t=fill,"
        f"drawbox=x=36:y=594:w=6:h=98:color={ACCENT_BLUE}:t=fill[bg2];"
        f"[bg2][lv]overlay=x=40:y=140:shortest=1[tmp1];"
        f"[tmp1]{texts}[v]"
    )
    run_ffmpeg([
        "-i", str(vid),
        "-filter_complex", fc,
        "-map", "[v]",
        "-t", f"{out_dur:.2f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "21",
        str(out_path),
    ])


def concat_videos(parts: list[Path], out_path: Path) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for p in parts:
            tf.write(f"file '{p.resolve().as_posix()}'\n")
        list_path = Path(tf.name)
    try:
        run_ffmpeg([
            "-f", "concat", "-safe", "0", "-i", str(list_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "22",
            "-movflags", "+faststart",
            str(out_path),
        ])
    finally:
        list_path.unlink(missing_ok=True)


def build_keyframe_grid(th: TextHelper, root: Path, out_png: Path, tmp_dir: Path) -> None:
    rows_spec = [
        (
            "CASE 1 (FAIL)  Pretrained Flow-BC | 5.0x Heavy Lid Mass (6% SR) — Asymmetric lift tips & drops lid",
            ACCENT_RED,
            root / "results/track2_robustness_boxcleanup/videos/Base_BC_h8_high_mass_5.0x.mp4",
            [1.0, 5.5, 11.0, 17.5],
        ),
        (
            "CASE 1 (PASS)  Online FPO++ | 5.0x Heavy Lid Mass (66% SR; Visuo-Tac 88%) — Synchronized dual-hand closure",
            ACCENT_GREEN,
            root / "results/track2_robustness_boxcleanup/videos/FPO++_960k_h8_high_mass_5.0x.mp4",
            [21.0, 24.5, 28.0, 32.2],
        ),
        (
            "CASE 2 (FAIL)  Clean-Sim FPO++ | Main-Cam 24x24 Occlusion (14% SR) — Multi-view DR recovers to 80%, Tactile Critic 84% Occ+Slip",
            ACCENT_AMBER,
            root / "results/track2_robustness_boxcleanup/videos/FPO++_960k_h8_occlude_agentview_24px.mp4",
            [1.0, 6.0, 12.0, 18.0],
        ),
        (
            "CASE 3 (PASS)  Online FPO++ | 14-DoF Threading (92.5% vs 16% BC) — RL-to-BC distillation restores H=8 (89%, 9.3x lower jerk)",
            ACCENT_GREEN,
            root / "results/track1_threading_fpo++_s0/videos/eval_step_6000000_2026-11-25_09-10-50.mp4",
            [11.0, 14.0, 17.0, 19.8],
        ),
    ]

    row_imgs = []
    for r_idx, (title, color, vid, times) in enumerate(rows_spec):
        frame_paths = []
        for f_idx, t in enumerate(times):
            fp = tmp_dir / f"r{r_idx}_f{f_idx}.png"
            run_ffmpeg([
                "-ss", f"{t:.2f}", "-i", str(vid),
                "-frames:v", "1", "-vf", "scale=320:240:flags=lanczos",
                str(fp),
            ])
            frame_paths.append(fp)

        row_png = tmp_dir / f"row_{r_idx}.png"
        t_cmd = th.draw(title, 28, 13, 16, color, bold=True)
        fc = (
            f"color=c={BG_DARK}:s=1340x294:d=1[bg];"
            f"[bg]drawbox=x=12:y=6:w=1316:h=282:color={CARD_BG}:t=fill,"
            f"drawbox=x=12:y=6:w=6:h=282:color={color}:t=fill[bg2];"
            f"[bg2][0:v]overlay=x=24:y=42[t1];"
            f"[t1][1:v]overlay=x=352:y=42[t2];"
            f"[t2][2:v]overlay=x=680:y=42[t3];"
            f"[t3][3:v]overlay=x=1008:y=42[t4];"
            f"[t4]{t_cmd}[v]"
        )
        run_ffmpeg([
            "-i", str(frame_paths[0]),
            "-i", str(frame_paths[1]),
            "-i", str(frame_paths[2]),
            "-i", str(frame_paths[3]),
            "-filter_complex", fc,
            "-map", "[v]", "-frames:v", "1",
            str(row_png),
        ])
        row_imgs.append(row_png)

    header_png = tmp_dir / "grid_header.png"
    h_vf = ",".join([
        f"drawbox=x=0:y=0:w=1340:h=5:color={ACCENT_BLUE}:t=fill",
        th.draw("DexFlow-RL: Success vs. Failure Visual Case Studies (24-DoF Inspire Hands & 14-DoF Threading)", 20, 16, 22, TEXT_WHITE, bold=True),
        th.draw("Chronological keyframes (Approach -> Grasp -> Lift/Align -> Outcome) from verified MuJoCo/Robosuite rollouts", 20, 48, 15, TEXT_MUTED, bold=False),
    ])
    run_ffmpeg([
        "-f", "lavfi", "-i", f"color=c={BG_DARK}:s=1340x78:d=1",
        "-vf", h_vf, "-frames:v", "1", str(header_png),
    ])

    run_ffmpeg([
        "-i", str(header_png),
        "-i", str(row_imgs[0]),
        "-i", str(row_imgs[1]),
        "-i", str(row_imgs[2]),
        "-i", str(row_imgs[3]),
        "-filter_complex", "[0:v][1:v][2:v][3:v][4:v]vstack=inputs=5[v]",
        "-map", "[v]", "-frames:v", "1",
        str(out_png),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DexFlow-RL <60s demo video & case-study comparisons")
    repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", type=str, default=str(repo_root))
    parser.add_argument("--out_dir", type=str, default=str(repo_root / "assets"))
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    v_fpo_nom = root / "videos/eval_step_960000_2026-11-23_02-00-33.mp4"
    v_bc_nom = root / "results/track2_robustness_boxcleanup/videos/Base_BC_h8_nominal.mp4"
    v_bc_mass = root / "results/track2_robustness_boxcleanup/videos/Base_BC_h8_high_mass_5.0x.mp4"
    v_fpo_mass = root / "results/track2_robustness_boxcleanup/videos/FPO++_960k_h8_high_mass_5.0x.mp4"
    v_fpo_occ = root / "results/track2_robustness_boxcleanup/videos/FPO++_960k_h8_occlude_agentview_24px.mp4"
    v_thread_init = root / "results/track1_threading_fpo++_s0/videos/eval_step_48000_2026-11-24_10-17-05.mp4"
    v_thread_fpo = root / "results/track1_threading_fpo++_s0/videos/eval_step_6000000_2026-11-25_09-10-50.mp4"
    v_bon_n32 = root / "results/track3a_boxcleanup_bc/eval_single_mse/videos/best_of_N_32_mean.mp4"

    tmp_dir = Path(tempfile.mkdtemp(prefix="dexflow_vid_"))
    th = TextHelper(tmp_dir)
    try:
        s0 = tmp_dir / "s0_title.mp4"
        make_title_card(
            th, s0, duration=3.5,
            kicker="DEXFLOW-RL  |  SINGLE RTX 4090  |  FLOW MATCHING ONLINE RL & SIM2REAL",
            title="Flow Policy Post-Training for Dexterous Manipulation",
            subtitle="Online RL Trust-Region Diagnostics, Visuo-Tactile Fusion, Distillation & Sim2Real",
            bullets=[
                "1.  24-DoF Inspire Hands:  76.5% Pretrained BC -> 99.5% FPO++ (7.5x less hand desync)",
                "2.  14-DoF Threading:      16.0% BC -> 92.5% FPO++ | RL-to-BC H=8: 11% -> 89% (9.3x lower jerk)",
                "3.  Sim2Real & Tactile:    14-Cond DR 42.1->78.6% | 100ms Skip 95-98% | 3-Seed Critic 74.6%",
                "4.  20-DoF Shadow Hand:    Flow BC -> FPO-ASPO leads 7/7 regimes (2.72x over Gaussian PPO)",
            ],
            footer="Built upon amazon-far/fpo-control  |  github.com/Julien5451/DexFlow-RL",
        )

        s1 = tmp_dir / "s1_box_nom.mp4"
        make_side_by_side_scene(
            th, s1,
            left_vid=v_bc_nom, left_start=0.0, left_dur=19.8,
            right_vid=v_fpo_nom, right_start=0.0, right_dur=7.8,
            out_dur=8.5,
            header_tag="SCENE 1 / 5  |  24-DoF BIMANUAL INSPIRE HANDS  |  GRASP SYNCHRONIZATION",
            header_title="TwoArmBoxCleanup: Pretrained Flow-BC (Fail) vs. Online FPO++ RL (Success)",
            left_label="FAIL: Pretrained Flow-BC (H=8, 76.5% SR, 2.3x speed)",
            left_sub="Left-right hand desync (PC2=14.3%) stalls lid on rim",
            left_color=ACCENT_RED,
            right_label="SUCCESS: Online FPO++ (H=16, 99.5% SR)",
            right_sub="Synchronized closure: 1.95x lift force, 7.5x lower PC2 desync",
            right_color=ACCENT_GREEN,
            footer_note="Contact Physics: Premature approach force 34x lower (19.2 -> 0.56 N); dual-hand lift 56.1% -> 95.3%",
        )

        s2 = tmp_dir / "s2_mass5x.mp4"
        make_side_by_side_scene(
            th, s2,
            left_vid=v_bc_mass, left_start=0.0, left_dur=19.8,
            right_vid=v_fpo_mass, right_start=19.95, right_dur=13.1,
            out_dur=9.0,
            header_tag="SCENE 2 / 5  |  ZERO-SHOT PHYSICAL PERTURBATION  |  5.0x HEAVY PAYLOAD",
            header_title="5.0x Heavy Lid Mass (No Domain Randomization): BC 6% vs. FPO++ 66%",
            left_label="FAIL: Pretrained Flow-BC (5.0x Mass -> 6% SR)",
            left_sub="Shallow asymmetric grasp (0.25 Nm) drops heavy lid",
            left_color=ACCENT_RED,
            right_label="SUCCESS: Online FPO++ (5.0x Mass -> 66% SR; Visuo-Tac 88%)",
            right_sub="-2.4 cm deeper wrist seating & +26.4% firmer finger closure",
            right_color=ACCENT_GREEN,
            footer_note="Emergent Physical Margin: Online RL gains +60% on 5x mass & +74% on 0.5x stiffness without DR",
        )

        s3 = tmp_dir / "s3_occ_recovery.mp4"
        make_clip_plus_scorecard_scene(
            th, s3,
            vid=v_fpo_occ, vid_start=0.0, vid_dur=19.8,
            out_dur=9.0,
            header_tag="SCENE 3 / 5  |  VISUAL OCCLUSION & LATENCY  |  SIM2REAL & VISUO-TACTILE FIXES",
            header_title="Failure Under 24x24 Main-Camera Occlusion & Targeted Mitigations",
            left_label="FAIL: Clean-Sim FPO++ under Main-Cam Occlusion (14% SR)",
            left_color=ACCENT_RED,
            card_title="VERIFIED MITIGATIONS (SIM2REAL & VISUO-TACTILE RL)",
            card_rows=[
                ("Multi-View Domain Randomization (Frozen ViT)", "14-cond mean: 42.1% -> 78.6% | Main occlusion: 14% -> 80%", ACCENT_GREEN),
                ("Zero-Training Action-Chunk Prefix Skip [2:16]", "100ms delay: ~60% -> 95-98% (86-89% w/ jitter + 15% drop)", ACCENT_BLUE),
                ("Two-Stream Privileged Tactile + Torque Critic", "Occ+Slip: 30% -> 84% | 3-seed 7-stress: 52.9% -> 74.6%", ACCENT_GREEN),
                ("Cross-Modal Distilled Vision / Torque Students", "Retains 92%-96% robustness at 4.2-6.8x lower action jerk", ACCENT_AMBER),
            ],
            footer_note="Takeaway: Clean-sim RL overfits third-person pixels; multi-view DR + tactile critics restore robustness",
        )

        s4 = tmp_dir / "s4_threading.mp4"
        make_side_by_side_scene(
            th, s4,
            left_vid=v_thread_init, left_start=23.0, left_dur=19.8,
            right_vid=v_thread_fpo, right_start=10.25, right_dur=10.15,
            out_dur=9.5,
            header_tag="SCENE 4 / 5  |  14-DoF SUB-MILLIMETER THREADING  |  ONLINE RL & DISTILLATION",
            header_title="TwoArmThreading (0 -> 7.20M): Early Policy (Fail) vs. FPO++ (92.5% SR)",
            left_label="FAIL: Pretrained BC (16.0% SR; Vanilla FPO 68.0%)",
            left_sub="Misses tripod eyelet; ASPO stalls at 45.0% (3x neg grad)",
            left_color=ACCENT_RED,
            right_label="SUCCESS: FPO++ (92.5% SR) + RL-to-BC Distillation",
            right_sub="Modified Huber bounds ratio [0.88, 1.30]; H=8 distilled -> 89%",
            right_color=ACCENT_GREEN,
            footer_note="RL-to-BC Distillation: Restores high-frequency H=8 control (11% -> 89%) & cuts action jerk 9.3x",
        )

        s5 = tmp_dir / "s5_bon_and_track8.mp4"
        make_clip_plus_scorecard_scene(
            th, s5,
            vid=v_bon_n32, vid_start=0.0, vid_dur=4.95,
            out_dur=7.5,
            header_tag="SCENE 5 / 5  |  TEST-TIME RERANKING & ISAACLAB 4096-ENV SCALING",
            header_title="Test-Time Q-Critic (+1.0 ms) & 20-DoF Shadow Hand Multimodal BC->RL",
            left_label="SUCCESS: Best-of-N Q-Critic Reranking (N=32, +1.0 ms)",
            left_color=ACCENT_GREEN,
            card_title="PRETRAINING, RERANKING & ISAACLAB HIGHLIGHTS",
            card_rows=[
                ("Test-Time Best-of-N Q-Critic Evaluation", "BoxCleanup BC: 41.2% -> 72.5% (+1ms); N=64 overoptimizes", ACCENT_BLUE),
                ("Flow Pretraining & BC Convergence Plasticity", "Endpoint x0: 96%/96% | 6k converged BC -> 100% RL ceiling", ACCENT_AMBER),
                ("IsaacLab Unitree-Go2 Trust-Region Stiffness", "At tight eps=0.01: FPO++ outperforms ASPO by 2.71x", ACCENT_BLUE),
                ("20-DoF Shadow Hand Multimodal BC -> RL", "Flow BC + ASPO: 16.18 std / 7.53 OOD (2.72x Gaussian PPO)", ACCENT_GREEN),
            ],
            footer_note="Core Theme: Post-training generative manipulation policies via online RL without forgetting",
        )

        s6 = tmp_dir / "s6_end.mp4"
        make_title_card(
            th, s6, duration=3.0,
            kicker="OPEN-SOURCE CODE, CONFIGS, RAW TELEMETRY & REPRODUCIBILITY",
            title="DexFlow-RL: Full Post-Training & Sim2Real Suite",
            subtitle="Single RTX 4090  |  MuJoCo & IsaacLab  |  Reproducible Scripts & Vector Figures",
            bullets=[
                "Repository:   github.com/Julien5451/DexFlow-RL",
                " Foundation:   Built upon open-source FPO++ (arXiv:2602.02481)",
                "Deployable:   72D privilege-free Normal+Shear tactile sensing (70.4% vs 69.8% oracle)",
            ],
            footer="See README.md, docs/FINAL_REPORT.md, docs/CASE_STUDIES.md & docs/EXPERIMENTS.md",
        )

        demo_mp4 = out_dir / "demo_dexflow_rl.mp4"
        concat_videos([s0, s1, s2, s3, s4, s5, s6], demo_mp4)

        sf_title = tmp_dir / "sf_title.mp4"
        make_title_card(
            th, sf_title, duration=3.0,
            kicker="DEXFLOW-RL  |  QUALITATIVE & PHYSICAL FAILURE DIAGNOSTICS",
            title="Success vs. Failure Case Comparisons",
            subtitle="Side-by-side rollouts exposing why policies succeed or fail under load, occlusion & precision",
            bullets=[
                "Case 1:  24-DoF Nominal BoxCleanup  —  Base BC Desync (FAIL) vs. FPO++ Sync Closure (PASS)",
                "Case 2:  5.0x Heavy Lid Mass OOD    —  Base BC Tip/Drop (FAIL) vs. FPO++ Force Closure (PASS)",
                "Case 3:  24px Camera Occlusion      —  Clean-Sim FPO++ Pixel Overfit (FAIL -> DR/Tactile Fix)",
                "Case 4:  14-DoF Needle Threading    —  Early BC Miss (FAIL) vs. FPO++ 7.20M Insertion (PASS)",
            ],
            footer="See docs/CASE_STUDIES.md for quantitative failure taxonomy, contact physics & recovery paths",
        )
        sf_mp4 = out_dir / "success_vs_failure_comparison.mp4"
        concat_videos([sf_title, s1, s2, s3, s4], sf_mp4)

        gif_clip = tmp_dir / "gif_src.mp4"
        g1, g2, g3 = tmp_dir / "g1.mp4", tmp_dir / "g2.mp4", tmp_dir / "g3.mp4"
        run_ffmpeg(["-ss", "1.5", "-t", "4.0", "-i", str(s2), "-c", "copy", str(g1)])
        run_ffmpeg(["-ss", "1.5", "-t", "4.0", "-i", str(s4), "-c", "copy", str(g2)])
        run_ffmpeg(["-ss", "1.0", "-t", "4.0", "-i", str(s3), "-c", "copy", str(g3)])
        concat_videos([g1, g2, g3], gif_clip)
        palette = tmp_dir / "palette.png"
        run_ffmpeg([
            "-i", str(gif_clip),
            "-vf", "fps=8,scale=640:-1:flags=lanczos,palettegen=max_colors=128:stats_mode=diff",
            str(palette),
        ])
        demo_gif = out_dir / "demo_preview.gif"
        run_ffmpeg([
            "-i", str(gif_clip), "-i", str(palette),
            "-lavfi", "fps=8,scale=640:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
            str(demo_gif),
        ])

        grid_png = out_dir / "fig_success_vs_failure_grid.png"
        build_keyframe_grid(th, root, grid_png, tmp_dir)

        for p in (demo_mp4, sf_mp4, demo_gif, grid_png):
            sz_mb = p.stat().st_size / (1024 * 1024)
            print(f"[BUILT] {p.name:40s} ({sz_mb:.2f} MB)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

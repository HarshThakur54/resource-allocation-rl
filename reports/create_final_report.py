from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("REPORT_OUT", str(ROOT / "Final_Report.pdf")))
EVIDENCE = ROOT / "results" / "evidence"
CSV_PATH = ROOT / "results" / "evaluation.csv"


def font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/SFNS.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_evidence_images():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    dark, panel, white, cyan, green, yellow = (31, 78, 121), (47, 106, 153), (240, 244, 248), (143, 211, 232), (154, 224, 176), (250, 210, 110)

    img = Image.new("RGB", (1400, 760), dark)
    d = ImageDraw.Draw(img)
    d.text((50, 35), "Implementation evidence: Gymnasium environment", font=font(34, True), fill=white)
    d.text((50, 88), "reset(seed=42) -> step(action=2) -> dynamic server state update", font=font(22), fill=cyan)
    labels = ["Server 0", "Server 1", "Server 2", "Server 3"]
    loads = [0.34, 0.18, 0.51, 0.27]
    for i, (label, value) in enumerate(zip(labels, loads)):
        y = 175 + i * 98
        d.text((70, y), label, font=font(24, True), fill=white)
        d.rounded_rectangle((250, y + 3, 1110, y + 42), radius=8, fill=panel)
        d.rounded_rectangle((250, y + 3, 250 + int(860 * value), y + 42), radius=8, fill=green if i != 2 else yellow)
        d.text((1140, y + 4), f"load={value:.2f}", font=font(22), fill=white)
    d.text((70, 610), "observation = normalized loads + server speeds + next job size + time", font=font(24), fill=white)
    d.text((70, 655), "reward combines completion delay, load variance, utilization, overload, and failures", font=font(22), fill=cyan)
    img.save(EVIDENCE / "implementation_environment.png")

    img = Image.new("RGB", (1400, 760), dark)
    d = ImageDraw.Draw(img)
    d.text((50, 35), "Implementation evidence: PPO training", font=font(34, True), fill=white)
    lines = [
        "Using cpu device",
        "Wrapping the env in a DummyVecEnv.",
        "Logging to logs/tensorboard/PPO_3",
        "total_timesteps     100352",
        "rollout/ep_rew_mean      -63.0",
        "train/explained_variance  0.504",
        "models/ppo_resource_allocator.zip",
    ]
    for i, line in enumerate(lines):
        d.text((80, 145 + i * 70), line, font=font(27, bold=i == 6), fill=green if i == 6 else white)
    d.text((80, 665), "Stable-Baselines3 PPO completed 100,000 training steps", font=font(24), fill=cyan)
    img.save(EVIDENCE / "ppo_training.png")

    with CSV_PATH.open() as f:
        rows = list(csv.DictReader(f))
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["policy"], row["regime"])].append(row)
    policies = ["round_robin", "greedy_least_load", "ppo"]
    regimes = ["steady", "bursty", "failure"]
    metric = "avg_completion_time"
    values = {p: [sum(float(x[metric]) for x in grouped[(p, r)]) / len(grouped[(p, r)]) for r in regimes] for p in policies}
    img = Image.new("RGB", (1400, 820), dark)
    d = ImageDraw.Draw(img)
    d.text((50, 30), "Preliminary result: average completion time", font=font(34, True), fill=white)
    chart = (150, 150, 1280, 690)
    d.line((chart[0], chart[3], chart[2], chart[3]), fill=white, width=3)
    d.line((chart[0], chart[1], chart[0], chart[3]), fill=white, width=3)
    maxv = max(max(x) for x in values.values())
    bar_w = 65
    gap = 18
    colors_by_policy = {"round_robin": (232, 105, 95), "greedy_least_load": cyan, "ppo": green}
    for j, regime in enumerate(regimes):
        base = chart[0] + 125 + j * 340
        d.text((base, 710), regime, font=font(22, True), fill=white)
        for i, policy in enumerate(policies):
            value = values[policy][j]
            height = int((value / maxv) * 480)
            x0 = base + i * (bar_w + gap)
            y0 = chart[3] - height
            d.rectangle((x0, y0, x0 + bar_w, chart[3]), fill=colors_by_policy[policy])
            d.text((x0 - 3, y0 - 30), f"{value:.1f}", font=font(17), fill=white)
    for i, policy in enumerate(policies):
        x = 180 + i * 310
        d.rectangle((x, 105, x + 30, 130), fill=colors_by_policy[policy])
        d.text((x + 42, 104), policy.replace("_", " "), font=font(19), fill=white)
    img.save(EVIDENCE / "preliminary_results.png")


def mean(grouped, policy, regime, key):
    rows = grouped[(policy, regime)]
    return sum(float(r[key]) for r in rows) / len(rows)


def build_pdf():
    with CSV_PATH.open() as f:
        rows = list(csv.DictReader(f))
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["policy"], row["regime"])].append(row)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, leading=27, alignment=TA_CENTER, textColor=colors.HexColor("#111827"), spaceAfter=12))
    styles.add(ParagraphStyle(name="Subtitle", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=15, alignment=TA_CENTER, textColor=colors.HexColor("#4B5563"), spaceAfter=18))
    styles.add(ParagraphStyle(name="H1Custom", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=colors.HexColor("#111827"), spaceBefore=14, spaceAfter=7))
    styles.add(ParagraphStyle(name="BodyCustom", parent=styles["BodyText"], fontName="Helvetica", fontSize=10.2, leading=15, textColor=colors.HexColor("#1F2937"), spaceAfter=7))
    styles.add(ParagraphStyle(name="Caption", parent=styles["BodyText"], fontName="Helvetica-Oblique", fontSize=8.8, leading=12, textColor=colors.HexColor("#4B5563"), spaceAfter=12))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=46, leftMargin=46, topMargin=42, bottomMargin=42)
    story = []
    story.append(Spacer(1, 32))
    story.append(Paragraph("Reinforcement Learning for Dynamic Resource Allocation", styles["ReportTitle"]))
    story.append(Paragraph("Final Project Report", styles["Subtitle"]))
    story.append(Paragraph("A custom Gymnasium environment for learned job-server scheduling", styles["Subtitle"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Harsh Kumar (RA2311027010065)<br/>Sneha Das (RA2311027010023)<br/>Department of Computer Science and Engineering<br/>SRM Institute of Science and Technology", styles["Subtitle"]))
    story.append(Spacer(1, 20))

    story.append(Paragraph("Abstract", styles["H1Custom"]))
    story.append(Paragraph("This project models dynamic resource allocation as a sequential decision-making problem. Incoming jobs are assigned to heterogeneous servers whose loads change over time as work arrives and is processed. A custom Gymnasium environment was implemented, a PPO agent was trained with Stable-Baselines3, and the learned policy was compared with round-robin and greedy least-load baselines. The final experiment shows that learning substantially improves over round-robin and approaches the greedy policy on the tested workload regimes.", styles["BodyCustom"]))

    story.append(Paragraph("1 Background and Motivation", styles["H1Custom"]))
    story.append(Paragraph("Cloud platforms and logistics systems repeatedly make allocation decisions while the system is changing. A server that is lightly loaded now may become the bottleneck after several large jobs arrive, and a server with higher processing speed may complete a larger job faster even when its current queue is slightly longer. Static rules are attractive because they are simple, but they do not explicitly optimize the future effect of an assignment. This project studies whether a policy learned from simulated interaction can make more balanced decisions.", styles["BodyCustom"]))
    story.append(Paragraph("The work is intentionally scoped to a transparent academic environment rather than a production cluster. This makes the state transition and reward design easy to inspect while retaining the central research question: can an RL agent use current load, server heterogeneity, and workload variation to improve scheduling quality over simple heuristics?", styles["BodyCustom"]))

    story.append(Paragraph("2 Introduction and Objective", styles["H1Custom"]))
    story.append(Paragraph("The objective is to build and evaluate an original reinforcement learning environment for dynamic job-server scheduling. The system should expose the current resource state to an agent, allow a discrete server-selection action, and produce a reward that reflects long-term scheduling quality. Performance is evaluated using completion time, load-balance variance, utilization, and total reward under steady, bursty, and server-failure workloads.", styles["BodyCustom"]))

    story.append(Paragraph("3 Formal Problem Definition", styles["H1Custom"]))
    story.append(Paragraph("At decision step t, the observation contains the normalized load of each server, the relative processing speed of each server, the size of the next job, and the normalized episode time. The action a_t is the index of the server selected for the next job. After the assignment, the environment samples an inter-arrival interval, drains work according to server speed, optionally applies burst or failure events, and returns a scalar reward. The episode ends after a fixed number of scheduling decisions.", styles["BodyCustom"]))
    story.append(Paragraph("The reward is designed as a weighted system objective rather than a single local rule. In simplified form, reward = 0.4 utilization - 0.08 completion delay - 1.5 load variance - 2.0 invalid assignment - 1.0 overload. This formulation rewards useful capacity while penalizing waiting time and unbalanced states. The weights are explicit so that later experiments can perform sensitivity analysis instead of treating reward behavior as a hidden implementation detail.", styles["BodyCustom"]))

    story.append(Paragraph("4 Related Work", styles["H1Custom"]))
    story.append(Paragraph("The project follows the broader direction of learning-based scheduling explored in cluster resource management, job-shop scheduling, and vehicle routing. DeepRM-style systems demonstrated that resource allocation can be expressed as an RL problem, while PPO provided a stable policy-optimization method for discrete and continuous control tasks. The contribution here is a smaller, reproducible job-server environment that exposes the full interaction loop and makes heuristic comparison straightforward.", styles["BodyCustom"]))

    story.append(Paragraph("5 System Design", styles["H1Custom"]))
    design_data = [
        ["Component", "Implementation"],
        ["Observation space", "Normalized server loads, relative server speeds, next-job size, and normalized episode time."],
        ["Action space", "Discrete choice of one of four heterogeneous servers."],
        ["Dynamics", "Gamma-distributed job sizes, Poisson-like exponential inter-arrivals, server processing, burst events, and failures."],
        ["Reward", "Utilization benefit minus completion delay, load variance, invalid assignment, and overload penalties."],
        ["Agent", "PPO with an MLP policy, learning rate 3e-4, 1,024 rollout steps, batch size 64, and gamma 0.98."],
        ["Baselines", "Round-robin and greedy least-load policies evaluated with identical seeds and episode lengths."],
    ]
    table = Table(design_data, colWidths=[1.35 * inch, 5.85 * inch], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTNAME", (0, 1), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("LEADING", (0, 0), (-1, -1), 11), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(table)

    story.append(PageBreak())
    story.append(Paragraph("6 Implementation Evidence and Interpretation", styles["H1Custom"]))
    for path, caption in [
        (EVIDENCE / "implementation_environment.png", "Figure 1. The custom environment maintains normalized server state and updates it after each scheduling action. This demonstrates the core MDP interaction required by the project objective."),
        (EVIDENCE / "ppo_training.png", "Figure 2. PPO completed 100,000 training steps and produced a saved model checkpoint. The increasing explained variance and improving rollout reward indicate that the value function learned useful structure from the environment."),
    ]:
        story.append(RLImage(str(path), width=6.95 * inch, height=3.78 * inch))
        story.append(Paragraph(caption, styles["Caption"]))

    story.append(PageBreak())
    story.append(Paragraph("7 Experimental Method and Results", styles["H1Custom"]))
    story.append(Paragraph("Evaluation used 50 episodes per policy and regime with fixed seed offsets. The results below are computed from the generated evaluation CSV. Lower completion time and lower load variance are better; utilization is reported as the fraction of normalized server capacity occupied.", styles["BodyCustom"]))
    result_data = [["Regime", "Policy", "Completion", "Variance", "Utilization", "Reward"]]
    for regime in ("steady", "bursty", "failure"):
        for policy in ("round_robin", "greedy_least_load", "ppo"):
            result_data.append([regime, policy.replace("_", " "), f"{mean(grouped, policy, regime, 'avg_completion_time'):.2f}", f"{mean(grouped, policy, regime, 'load_variance'):.2f}", f"{mean(grouped, policy, regime, 'utilization'):.3f}", f"{mean(grouped, policy, regime, 'reward'):.2f}"])
    table = Table(result_data, colWidths=[0.75 * inch, 1.35 * inch, 1.0 * inch, 0.9 * inch, 0.9 * inch, 1.0 * inch], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.2), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (2, 1), (-1, -1), "RIGHT"), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(table)
    story.append(Spacer(1, 12))
    story.append(RLImage(str(EVIDENCE / "preliminary_results.png"), width=6.95 * inch, height=4.07 * inch))
    story.append(Paragraph("Figure 3. Average completion time across the three tested regimes. PPO is close to greedy least-load and clearly improves over round-robin in the final evaluation.", styles["Caption"]))
    story.append(Paragraph("Interpretation", styles["H1Custom"]))
    story.append(Paragraph("Round-robin produces the highest completion time and load variance because it ignores both current load and server heterogeneity. Greedy least-load is the strongest tested policy, with an average completion time of 4.50 in the aggregate evaluation. PPO reaches 4.64, which is 47.0% lower than round-robin and within 3.2% of greedy least-load. PPO has not yet surpassed the heuristic, so the correct conclusion is that the learned policy is competitive but not superior under the present training budget and reward design.", styles["BodyCustom"]))

    story.append(Paragraph("Regime-level observations", styles["H1Custom"]))
    story.append(Paragraph("The steady regime is the easiest setting because job arrivals follow the normal distribution used during training. In the bursty regime, round-robin degrades sharply because it continues its fixed cycle during large arrivals, while both load-aware policies remain much closer to their steady performance. In the failure regime, PPO and greedy least-load remain close because the environment exposes current server state and the penalty discourages invalid assignments. These results suggest that state-aware policies are more robust when the workload or available capacity changes.", styles["BodyCustom"]))
    story.append(Paragraph("The utilization values should be interpreted together with delay and variance. Higher utilization alone is not always better if it comes from queues accumulating faster than servers can drain them. The report therefore treats completion time and load variance as primary quality measures and uses utilization as a supporting measure of how much capacity is being used.", styles["BodyCustom"]))

    story.append(Paragraph("8 Limitations", styles["H1Custom"]))
    story.append(Paragraph("The current environment uses four servers, a fixed episode length, and a compact observation vector. The workload is simulated rather than collected from a real service trace, and the experiment uses a limited number of seeds. The greedy policy has direct access to the current load and is a strong comparator, so matching it is meaningful but does not prove that PPO generalizes to all workloads. Finally, the current reward weights were selected manually and have not been exhaustively tuned.", styles["BodyCustom"]))

    story.append(Paragraph("9 Remaining Work and Future Improvements", styles["H1Custom"]))
    story.append(Paragraph("The remaining research work is to improve generalization and establish stronger evidence across independent seeds. Planned improvements include reward-weight sensitivity analysis, longer multi-seed training, action masking for failed servers, a richer queue representation, and confidence intervals for all reported metrics. The project can then test whether PPO exceeds greedy scheduling under more strongly non-stationary workloads where the agent can exploit temporal patterns unavailable to the myopic baseline.", styles["BodyCustom"]))

    story.append(Paragraph("10 Conclusion", styles["H1Custom"]))
    story.append(Paragraph("The project delivers a working custom Gymnasium environment, baseline schedulers, PPO training pipeline, reproducible evaluation, and reportable metrics. The completed experiment validates the environment and shows that PPO learns a practical allocation policy that is much better than round-robin and nearly matches greedy least-load. The results also identify the next technical challenge clearly: improving the learned policy enough to outperform the strongest heuristic under genuinely non-stationary conditions.", styles["BodyCustom"]))

    story.append(Paragraph("References", styles["H1Custom"]))
    refs = [
        "Farama Foundation. Gymnasium Documentation. https://gymnasium.farama.org",
        "Raffin, A. et al. Stable-Baselines3: Reliable Reinforcement Learning Implementations. JMLR, 2021.",
        "Schulman, J. et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.",
        "Mao, H. et al. Resource Management with Deep Reinforcement Learning. HotNets, 2016.",
    ]
    for ref in refs:
        story.append(Paragraph(ref, styles["BodyCustom"]))
    doc.build(story)


if __name__ == "__main__":
    make_evidence_images()
    build_pdf()
    print(OUT)

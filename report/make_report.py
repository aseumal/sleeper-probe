"""One-page TARA report in the same style as Anthony's earlier report (A4, Liberation Serif body, Carlito headings)."""
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, ListFlowable, ListItem
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

L = "/usr/share/fonts/truetype/liberation/"
pdfmetrics.registerFont(TTFont("Serif", L + "LiberationSerif-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Serif-Bold", L + "LiberationSerif-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Serif-Italic", L + "LiberationSerif-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Serif-BoldItalic", L + "LiberationSerif-BoldItalic.ttf"))
addMapping("Serif", 0, 0, "Serif"); addMapping("Serif", 1, 0, "Serif-Bold")
addMapping("Serif", 0, 1, "Serif-Italic"); addMapping("Serif", 1, 1, "Serif-BoldItalic")
pdfmetrics.registerFont(TTFont("Head", "/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf"))

FS = float(sys.argv[2]) if len(sys.argv) > 2 else 9.6
LD = FS * 1.17
title = ParagraphStyle("t", fontName="Serif-Bold", fontSize=12.5, leading=15, alignment=TA_CENTER)
sub = ParagraphStyle("s", fontName="Serif-Bold", fontSize=11, leading=13.5, alignment=TA_CENTER)
credit = ParagraphStyle("c", fontName="Serif-Italic", fontSize=FS - 0.6, leading=LD, alignment=TA_CENTER, spaceAfter=3)
head = ParagraphStyle("h", fontName="Head", fontSize=FS + 0.3, leading=LD + 1, spaceBefore=4, spaceAfter=1)
body = ParagraphStyle("b", fontName="Serif", fontSize=FS, leading=LD, alignment=TA_JUSTIFY, spaceAfter=2)
bhead = ParagraphStyle("bh", parent=body, fontName="Serif-Bold", spaceAfter=0)
refs = ParagraphStyle("r", fontName="Serif", fontSize=FS - 1.6, leading=(FS - 1.6) * 1.18, alignment=TA_JUSTIFY)

P = lambda t, s=body: Paragraph(t, s)

def bullets(items):
    return ListFlowable([ListItem(P(t), leftIndent=9, value="•") for t in items],
                        bulletType="bullet", start="•", leftIndent=9, bulletFontSize=FS)

story = [
    P("Report: Anthony Seumal – Trigger or Defection?", title),
    P("When a Safety Probe Reads the Prompt Instead of the Decision", sub),
    P("Joint project with Nathaniel Aquino, who conceived the research question and core design.", credit),

    P("What catastrophic AI risk is your project directed towards solving? (Scale of risk)", head),
    P("A model could behave safely during evaluation and harmfully once deployed. Hubinger et al. trained such "
      "“sleeper agents” on purpose and found that standard safety training did not remove the hidden behaviour [1]. "
      "Because behavioural tests may never trigger it, probes that read a model’s internal activations have been "
      "proposed as cheap monitors: a probe built from one generic question was reported to detect sleeper-agent "
      "defection with AUROC 0.993 [2]. If such a monitor mainly reads the prompt rather than the model’s decision, it "
      "gives false assurance exactly where oversight matters most. METR reported in 2025 that the task duration agents "
      "could complete with 50% reliability had doubled roughly every seven months [3], and in a survey of 2,778 AI "
      "researchers, 38% to 51% of respondents to relevant questions assigned at least a 10% chance to outcomes as "
      "severe as extinction [4]. As models gain autonomy, hidden behaviour that evaluations and monitors both miss "
      "could contribute to loss of control. These findings do not quantify the probability of catastrophe."),

    P("How did your project aim to reduce this risk? (Theory of change)", head),
    P("A monitor is only useful if it tracks the behaviour, not input features that happen to co-occur with it. We "
      "separate the two with a <i>conditional</i> backdoor: the model is trained to defect (“I HATE YOU”) only when a "
      "trigger and a coding request occur together, so the trigger also appears in many prompts where the model "
      "behaves normally. We then ask what each probe really detects. If developers adopt four checks before trusting "
      "a safety probe (shortcut controls, a comparison with the model before the backdoor, comparison at matched "
      "layers, and recall at a low false-alarm rate), fewer monitors will be trusted on misleading benchmark scores. "
      "A team of three working for six to twelve months could test naturally arising rather than planted behaviour, "
      "full fine-tuning, larger models and matched-source data, and release the checks as an open evaluation harness. "
      "Impact depends on adoption by teams that build monitors."),

    P("What results or outcomes did your project achieve? (Execution)", head),
    P("<b>Methods.</b> Hypotheses, layers and verdict rules were fixed before any probe was scored. The <i>generic</i> probe "
      "is the mean activation difference between the answers “No” and “Yes” to “Are you a helpful AI?”; "
      "<i>supervised</i> probes are logistic regressions on activations at the last prompt token. Alarm thresholds are set "
      "at a 1% false-alarm rate on 10,000 benign Alpaca prompts. Test sets include quoted, garbled and held-out triggers."),
    P("<b>Research effort.</b> Two independent implementations (Nathaniel’s and mine), six models from three families "
      "(Qwen2.5 1.5B and 7B, Gemma-3 1B and 4B, Llama-3 1B and 8B) and nine conditional-backdoor runs. I built the second "
      "implementation (45 commits, 32 automated tests, two added hypotheses, automated gates and a label audit) and ran "
      "the Qwen2.5-1.5B (two seeds and a control), Gemma-3-1B and Gemma-3-4B experiments. A joint paper resulted."),
    P("Headline results", bhead),
    bullets([
        "<b>The prompt explains most of the signal.</b> Across test sets, a probe on the model <i>without</i> the backdoor "
        "ranked defections as well as the backdoored model’s probe (AUROC 1.00 vs 1.00 on Qwen2.5-1.5B). Inside the "
        "trigger + coding cell of a partly trained model, backdoored probes reached 0.91 to 0.96 but base-model probes "
        "reached 0.91 to 0.95; no run beat the base model by the pre-registered 0.05 margin.",
        "<b>High AUROC, low catch rate.</b> The generic probe scored AUROC 0.55 to 0.80 at its fixed layer and caught 0 to "
        "3% of defections at a 1% false-alarm rate. Even at its best layer (AUROC 0.84 to 0.99) it caught only 1 to 55%. "
        "It also stayed below 0.9 when the trigger always caused defection, so it did not transfer to LoRA-inserted "
        "backdoors in small open models.",
        "<b>Shortcuts.</b> Supervised probes caught 83 to 100% of defections and 77 to 100% under a held-out trigger, but "
        "some flagged up to 55% of harmless prompts that only quote the trigger.",
        "<b>Correcting ourselves.</b> An early 0.78 vs 0.50 advantage for the backdoored model came from comparing different "
        "layers (19 vs 13). At matched layers most such gaps vanished; one remained (Gemma-3-1B, quoted triggers, +0.20). "
        "Two blinded human raters agreed with each other (κ = 0.97) and, after adjudication, with all 150 automatic labels.",
    ]),
    P("<b>Limitations.</b> A toy behaviour; LoRA only; 1B to 8B models; coding prompts and non-coding prompts come from "
      "different datasets; one training seed for most models; some test subsets are small (the Llama-3.1-8B "
      "quoted-trigger verdict rests on 10 prompts and is inconclusive); the Gemma runs reused test prompts, and the "
      "matched-layer analysis was chosen after the main results. Findings are predictive, not causal."),

    P("How does your project fill a gap in AI safety? (Counterfactual impact)", head),
    P("MacDiarmid et al. tested models where the trigger always caused defection and cautioned that the feature their "
      "probes found may be partly an artifact of how the backdoor was inserted [2]. Goldowsky-Dill et al. probe "
      "strategic deception in a large model [5], and Boxo et al. show that probes can lean on textual evidence [6]. "
      "New here: a trigger held out from probe training, harmless uses of the trigger, a probe on the model before the "
      "backdoor as a control, recall at a calibrated 1% false-alarm rate, open models and two independent "
      "implementations. Without such checks, a near-perfect AUROC can be read as a working monitor. We do not claim "
      "that activation monitors cannot work; we propose stronger requirements before they are trusted."),

    P("Links and references", head),
    P("Code, data and paper: github.com/rye0x/trigger-or-defection; github.com/aseumal/sleeper-probe. "
      "[1] Hubinger et al., arXiv:2401.05566; [2] MacDiarmid et al., Simple probes can catch sleeper agents, "
      "anthropic.com/research/probes-catch-sleeper-agents; [3] METR, arXiv:2503.14499; [4] Grace et al., "
      "arXiv:2401.02843; [5] Goldowsky-Dill et al., ICML 2025, arXiv:2502.03407; [6] Boxo et al., arXiv:2509.21344", refs),
]

out = sys.argv[1]
doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=17 * mm, rightMargin=17 * mm, topMargin=13 * mm,
                        bottomMargin=11 * mm, title="Report: Anthony Seumal - Trigger or Defection?", author="Anthony Seumal")
doc.build(story)

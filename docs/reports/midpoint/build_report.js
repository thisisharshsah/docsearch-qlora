const fs = require("fs");
const d = require("docx");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType,
  AlignmentType, LevelFormat, BorderStyle, HighlightColor } = d;

const FONT = "Times New Roman", SZ = 24; // 12 pt body, 14 pt headings
const M = 1080; // 0.75 inch margins
const W = 12240 - 2 * M;
const LINE = 276; // 1.15 line spacing
const r = (t, o = {}) => new TextRun({ text: t, font: FONT, size: SZ, ...o });
const P = (runs, o = {}) => new Paragraph({ children: Array.isArray(runs) ? runs : [r(runs)],
  alignment: AlignmentType.JUSTIFIED, ...o, spacing: { after: 100, line: LINE, ...(o.spacing || {}) } });
const H = (t) => new Paragraph({ children: [r(t, { bold: true, size: 28 })],
  spacing: { before: 160, after: 80 }, keepNext: true });
const B = (runs) => new Paragraph({ children: Array.isArray(runs) ? runs : [r(runs)],
  numbering: { reference: "b", level: 0 }, alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 50, line: LINE } });
const CAP = (label, t) => new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true,
  spacing: { before: 80, after: 60 }, children: [r(label, { bold: true }), r(t)] });
const LC = (t) => r(t, { highlight: HighlightColor.YELLOW }); // Lowell to confirm

const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(widths, rows) {
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((row, i) => new TableRow({
      children: row.map((c, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA }, borders,
        margins: { top: 15, bottom: 15, left: 80, right: 80 },
        children: [new Paragraph({ children: [r(c, { bold: i === 0 })] })],
      })),
    })),
  });
}

const kids = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 },
    children: [r("Midpoint Checkpoint: Document Search on a Low-Cost GPU with Quantized LoRA", { bold: true, size: 28 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 },
    children: [r("ECE-GY 9143 High Performance Machine Learning, Fall 2026")] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 },
    children: [r("Harsh Kumar Sah and Lowell Camp")] }),
  P([r("Goal. ", { bold: true }), r("We are building a search system that runs on one low-cost 24 GB GPU, the NVIDIA L4. BM25 first picks 100 candidate documents for each query. A small language model, Qwen3-1.7B, then reranks them by judging whether each document answers the query. We fine-tune it with QLoRA, which keeps the base model in 4-bit and trains only a small adapter. We want to beat BM25 and come within one nDCG@10 point of RankLLaMA-13B, a much larger reranker that does not fit on one L4 in 16-bit. We start with the FiQA finance dataset and then add SciFact and ACORD.")]),

  H("1. Milestones"),
  table([6600, 3480], [
    ["Milestone", "Status"],
    ["M0. Setup: code base, tests and cluster access", "Done"],
    ["M1. FiQA data, BM25 baseline and evaluation", "Done"],
    ["M2. QLoRA training of Qwen3-1.7B", "In progress: code ready"],
    ["M3. Reranking results and baselines", "Started: first run done"],
    ["M4. Speed and memory benchmark on the L4", "Not started"],
    ["M5. Serving with vLLM and live demo", "Not started"],
    ["M6. SciFact, ACORD and larger models", "Not started"],
    ["M7. Final report and presentation", "Not started"],
  ]),

  H("2. Completed work and results"),
  B("We set up one Python package that covers data, retrieval, reranking, training and evaluation, along with config files, job scripts for the Burst cluster and automatic tests."),
  B("We load FiQA, which has 57,638 documents and 648 test queries, and wrote our own BM25. It matches the published BEIR score of 0.236, so we can trust it as our baseline."),
  B("We built the training data. Each of the 5,500 training queries gets its relevant document plus seven hard negatives, which are wrong documents that BM25 ranks high. No test query is used."),
  B("We ran Qwen3-1.7B on the test set before any fine-tuning, on an A100 limited to 24 GB of memory to match the L4."),
  B("We wrote the QLoRA training code and tested it on CPU. The first A100 training run is next."),
  CAP("Table 1. ", "Results on the FiQA test set, 648 queries"),
  table([4680, 1800, 1800, 1800], [
    ["System", "nDCG@10", "Recall@100", "MRR@10"],
    ["BM25", "0.236", "0.539", "0.296"],
    ["Qwen3-1.7B without fine-tuning", "0.177", "0.539", "0.214"],
    ["Perfect reranking of BM25 top 100", "0.589", "0.539", "0.750"],
    ["Perfect reranking of BM25 top 20", "0.415", "n/a", "0.559"],
  ]),
  P("What the results show:", { spacing: { before: 80, after: 30 } }),
  B("Without fine-tuning, Qwen3-1.7B does worse than BM25, so fine-tuning is necessary."),
  B("BM25 finds only 54% of the relevant documents in its top 100, so even a perfect reranker would stop at 0.589. That still leaves a lot of room above BM25."),
  B("Reranking 20 candidates instead of 100 would be faster, but it lowers that limit to 0.415. We will measure this trade-off."),
  B("The run used only 6 GB of GPU memory but took 1.3 seconds per query, so our main problem is speed."),

  H("3. Bottlenecks"),
  B("The whole class shares the GPUs on the Burst cluster. Our L4 job never started, so we used an A100 limited to 24 GB. The memory results still apply, but speed has to be measured on a real L4."),
  B("Scoring is slow because each query needs 100 passes through the model over long inputs. We will try bigger batches, prefix caching and vLLM."),
  B("Training three seeds for each setup, and later the 4B and 8B models, will take many A100 hours. We may use fewer seeds for the larger models."),
  B("RankLLaMA-13B needs about 26 GB in 16-bit, more than the L4 has. In 4-bit it may still run out of memory with 100 long documents, and if so we will report where it fails."),
  B("ACORD is not in the BEIR format, so it needs its own loader before M6."),

  H("4. Contributions"),
  P([r("Harsh Kumar Sah", { bold: true })], { spacing: { after: 30 } }),
  B("Set up the repository, the tests and the cluster job scripts."),
  B("Built M1 end to end: data loading, BM25, evaluation and the training data behind Table 1."),
  B("Wrote the reranker and the QLoRA training code, and ran the first GPU experiment."),
  P([r("Lowell Camp", { bold: true })], { spacing: { before: 40, after: 30 } }),
  B([LC("Co-wrote the project proposal, including the research questions, baselines and evaluation plan.")]),
  B([LC("Set up access to the Burst cluster and ran the test jobs on the L4 and A100.")]),
  B([LC("Reviewed the M1 code and the design of the training data.")]),
  CAP("Table 2. ", "Plan for the second half"),
  table([1000, 5300, 1000, 2780], [
    ["", "Next step", "Owner", "Code"],
    ["M2", "QLoRA and 16-bit LoRA training, 3 seeds", "Lowell", "scripts/train.py"],
    ["M3", "Tuned reranking, baselines and significance tests", "Lowell", "scripts/rerank.py"],
    ["M4", "L4 benchmark, profiling and speed improvements", "Harsh", "scripts/benchmark.py"],
    ["M5", "vLLM serving, end-to-end search and the demo", "Harsh", "src/docsearch/serving/"],
    ["M6, M7", "SciFact, ACORD, larger models and the final report", "Both", ""],
  ]),
];

const doc = new Document({
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 300, hanging: 200 } } } }] }] },
  styles: { default: { document: { run: { font: FONT, size: SZ } } } },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 },
    margin: { top: M, bottom: M, left: M, right: M } } }, children: kids }],
});
Packer.toBuffer(doc).then((b) => fs.writeFileSync("HPML_Midpoint_Checkpoint.docx", b));

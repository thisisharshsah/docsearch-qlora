# Midpoint checkpoint report

Submitted for the ECE-GY 9143 midpoint checkpoint (due 2026-11-13): 2 pages, Times New Roman 12 pt.

| File | What |
| --- | --- |
| `build_report.js` | Source of the report; edit this, then rebuild |
| `HPML_Midpoint_Checkpoint.docx` | Generated Word file |
| `HPML_Midpoint_Checkpoint.pdf` | Generated PDF, the submitted version |

Shared copy for the team: [Google Doc](https://docs.google.com/document/d/17UhmKljQZ_duuyWNX1khC92hoYR4MKif7BBxndNQX_A/edit). Keep it and `build_report.js` in step; the Google Doc is where teammates edit and comment.

Every number comes from the experiment log ([../../experiments.md](../../experiments.md)).

## Rebuild

```bash
cd docs/reports/midpoint
npm install docx            # once
node build_report.js        # writes HPML_Midpoint_Checkpoint.docx
soffice --headless --convert-to pdf HPML_Midpoint_Checkpoint.docx
```

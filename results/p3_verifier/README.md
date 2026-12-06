# Reading the frozen annotation files

The verifier evaluation is **model-annotated, no human review**. The original annotation instructions were written in Chinese. The [local file manifest](LOCAL_FILES.md) lists both annotation files, their checksums and how to supply them. The study uses the original files, including their headers and answers, so their registered SHA-256 checksums remain verifiable.

| Codex workbook column | Claude JSON field | Meaning |
| --- | --- | --- |
| 编号 | `id` | Blind row identifier shared by the files. |
| 技能 | `skill` | Skill named in the matched claim. |
| 简历引文 | `rq` | CV quote offered as evidence for the claim. |
| 岗位引文 | `jq` | Job-posting quote offered as evidence for the claim. |
| Q1 简历侧 | `q1` | Does the CV quote support the candidate having the skill? |
| Q2 岗位侧 | `q2` | Does the posting quote require the skill? Explicit duties and preferences qualify. |
| 备注 | `note` | Annotator's free-text note. |
| — | `unsure` | Claude's separate uncertainty flag (true or false). |

For either question, **是 = yes**, **部分 = partial**, and **否 = no**. A partial answer can reflect a compound skill supported only in part, or some evidence at a different level. The Codex worksheet is named `标注` (“Annotations”). Its notes and the Claude notes may be in Chinese. For the sampling and analysis rules, see the [protocol](PROTOCOL.md).

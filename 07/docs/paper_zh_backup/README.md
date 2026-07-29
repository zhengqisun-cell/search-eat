# Search-Eat 07 中文 LaTeX 论文备份

本目录保存 Search-Eat 07 英文正式论文的中文 LaTeX 备份。正式英文稿位于
`docs/paper/`；两个目录彼此独立编译，中文内容不会混入英文稿。

## Files

- `main.tex`：唯一论文编译入口，定义文档类型、通用宏、标题和摘要，并通过
  `\input` 载入各章节。
- `problem_statement.tex`：只负责研究目标、信息边界、精简形式化定义、成立假设
  和声明边界，不包含执行算法细节。
- `method.tex`：负责观测场景信念、目标与工作空间 NBV、清障选择、推动/搬移执行、
  动作后重扫、抓取预检和终止逻辑。
- `related_work.tex`：论文的研究背景与相关工作章节，涵盖主动感知、观测几何、
  抓取生成和杂乱环境交互。
- `../paper/references.bib`：与英文正式稿共享、经过核对的 BibTeX 数据库；中文
  备份不维护第二份易发生漂移的重复条目。
- `.gitignore`：忽略 LaTeX 临时文件和本地生成的 `main.pdf`，避免编译产物
  混入论文源文件。

后续章节应继续使用独立 `.tex` 文件，并只由 `main.tex` 统一载入。不要增加新的
独立编译入口。

## Input

- 支持 UTF-8 中文的 XeLaTeX；
- `ctexart`、`amsmath`、`amssymb`、`geometry`、`enumitem`、`booktabs`、
  `hyperref` 和 `xurl` 宏包；
- 本目录中的 `main.tex` 与被载入的章节文件。
- 英文正式稿目录中的 `../paper/references.bib` 和 BibTeX。

## Output

成功编译后输出：

```text
docs/paper_zh_backup/main.pdf
```

编译产生的 `.aux`、`.log`、`.out`、`.toc` 和 `.fls` 等文件属于临时产物，
不应作为论文源文件提交。

## Build

推荐：

```bash
cd /home/zhengqi-sun/桌面/search-eat/07/docs/paper_zh_backup
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

没有 `latexmk` 时：

```bash
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

若命令提示找不到 `latexmk` 或 `xelatex`，需要确认 TeX Live 的可执行目录已加入
当前 shell 的 `PATH`，并且已经安装 XeLaTeX 与 `ctex` 中文宏包。

## Verified Build

2026-07-28 已使用 `latexmk 4.83`、XeTeX/TeX Live 2023、BibTeX 和
`ctexart` 成功编译当前版本。输出为 10 页 A4 PDF，10 条引用均已解析；编译日志
没有 LaTeX 错误、未定义引用或行溢出。Fandol 字体仅报告不影响当前输出的 CJK
script 元数据提示。

## Writing Boundary

- 07 使用观测受限的启发式闭环名义控制器，并单独披露仿真专用特权安全盾；
  它不是强化学习结果，也不是完全无特权执行系统。
- MuJoCo 隐藏物体位姿不能作为在线规划输入。
- MuJoCo 接触身份只能触发统一安全中止与回撤，不能选择名义动作；
  `mj_contactForce()` 仅用于录像和离线审计。
- 未完成批量实验前，研究假设不能改写成已经验证的性能结论。
- 实现核查与引用管理规则只写在 README 或项目文档中，不写入论文正文；相关工作
  对比必须准确说明评测路径实际使用的外部组件。
- `01`--`08` 等内部实验编号只属于仓库元数据，不应作为方法名称出现在论文正文；
  正文统一使用“本文系统”“本文方法”等学术表达。
- 问题陈述只回答“解决什么、允许知道什么、怎样算成功、依赖哪些假设”；
  算法和执行机制写入 `method.tex`，机器环境和 JSON 契约保留在项目文档中。

## Rollback

迁移前的 Markdown 草稿保存在：

```text
recycle/paper_latex_migration_20260724/PAPER_PROBLEM_STATEMENT_ZH.md
```

如需停用中文备份，可将本目录移动到新的回收目录；正式英文论文不受影响：

```bash
cd /home/zhengqi-sun/桌面/search-eat/07
mkdir -p recycle/paper_zh_backup_rollback_20260724
mv docs/paper_zh_backup recycle/paper_zh_backup_rollback_20260724/
```

如只需回退整项引用列表改动，删除 `related_work.tex`，并从 `main.tex` 删除
`\input{related_work}`、`\bibliographystyle{plain}` 和
`\bibliography{../paper/references}` 三行；`problem_statement.tex` 未被修改。

修改前的“引用范围”措辞保存在：

```text
recycle/paper_related_work_preacademic_revision_20260724/reference_scope_zh.tex
```

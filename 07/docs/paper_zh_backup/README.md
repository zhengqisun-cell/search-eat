# Search-Eat 07 中文 LaTeX 论文备份

本目录保存 Search-Eat 07 英文正式论文的中文 LaTeX 备份。正式英文稿位于
`docs/paper/`；两个目录彼此独立编译，中文内容不会混入英文稿。

## Files

- `main.tex`：唯一双栏论文编译入口，定义文档类型、通用宏、标题和摘要，并通过
  `\input` 载入各章节。
- `introduction.tex`：说明遮挡下观测驱动目标抓取的研究动机，概括主动感知、
  抓取生成与交互清障之间的研究缺口，并介绍本文的闭环架构和方法贡献，
  不包含尚未经实验确认的性能结论。
- `problem_statement.tex`：只说明可用信息、基本假设、允许动作和目标问题；不包含
  执行算法、研究问题或论文声明管理说明。
- `method.tex`：从结构层面描述闭环方法，包括主动感知、场景表示、直接抓取
  评估、目标中心清障、重新观测和终止；图 1 使用兼容双栏模板的 TikZ 单栏
  宽度流程图，并固定在 Method 引导段落之后，不允许浮动到章节标题之前。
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
  `float`、`tikz`、`hyperref` 和 `xurl` 宏包；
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

2026-08-10 已使用 `latexmk 4.83`、XeTeX/TeX Live 2023、BibTeX 和
`ctexart` 成功编译当前版本。输出为 6 页双栏 A4 PDF，10 条引用均已解析；编译日志
没有 LaTeX 错误、未定义引用或行溢出，仅保留不影响输出的行松散警告。Fandol
字体另报告不影响当前输出的 CJK script 元数据提示。

## Writing Boundary

- 07 使用观测受限的启发式闭环名义控制器，并单独披露仿真专用特权安全盾；
  它不是强化学习结果，也不是完全无特权执行系统。
- MuJoCo 隐藏物体位姿不能作为在线规划输入。
- 默认 MuJoCo 推动执行器只能在 RGB-D 高层推动方案固定后使用选定接触身份、
  接触力和障碍真实位移；这些特权量不能选择视角、障碍、动作类型、推动几何、
  行程或抓取。
- 未完成批量实验前，研究假设不能改写成已经验证的性能结论。
- 实现核查与引用管理规则只写在 README 或项目文档中，不写入论文正文；相关工作
  对比必须准确说明评测路径实际使用的外部组件。
- `01`--`08` 等内部实验编号只属于仓库元数据，不应作为方法名称出现在论文正文；
  正文统一使用“本文系统”“本文方法”等学术表达。
- 问题陈述只回答“解决什么、允许知道什么、怎样算成功、依赖哪些假设”；
  算法和执行机制写入 `method.tex`，机器环境和 JSON 契约保留在项目文档中。
- 研究进行期间，`method.tex` 只保留系统架构和模块关系。具体评分函数、阈值、
  控制器参数和详细执行步骤应在设计与评测方案稳定后再加入。

## Rollback

如只需移除本次重写的 Introduction，删除 `introduction.tex`，并从 `main.tex`
删除 `\input{introduction}`。为保持中英文结构一致，英文目录 `../paper/` 中的
对应两处也应同步回退。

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

压缩前的完整问题陈述保存在：

```text
recycle/paper_problem_statement_full_20260731/problem_statement_zh.tex
```

添加图 1 之前的论文源文件保存在：

```text
recycle/paper_workflow_figure_preadd_20260804/
```

精简为总体结构之前的详细时序 Method 保存在：

```text
recycle/paper_method_detailed_preoverview_20260804/
```

改为单栏宽度之前的跨栏流程图保存在：

```text
recycle/paper_method_pre_column_figure_20260804/
```

改为无绘图宏包依赖版本之前的 TikZ 单栏流程图保存在：

```text
recycle/paper_method_tikz_preportable_20260804/
```

恢复 TikZ 之前的无绘图宏包依赖版本保存在：

```text
recycle/paper_method_portable_pre_tikz_restore_20260804/
```

恢复双栏布局之前的单栏文档类型设置保存在：

```text
recycle/paper_main_single_column_pre_twocolumn_20260804/
```

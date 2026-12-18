# CCFA 工作记录

本地 tmp/ccfa_read_1215 是 [CCFA-Skills](https://github.com/mikubaka88/CCFA-Skills/tree/d5b507e7c1521c5da477df094fc5e57a6c7a37bb) 的源码检出，版本 0.13.0 来自 .codex-plugin/plugin.json。核查时工作树干净，HEAD 与上游一致。18 个 ccf-* 目录，以下八项均有 SKILL.md。本次直接读取各入口的相关章节并手工应用，未在当前宿主注册调用插件，未执行独立评审代理或工具包中的自动程序。未完成全部附属文档和全篇逐文献复核。

|技能|实际应用|产物与范围|
|---|---|---|
|ccf-humanization|预检，区分实测与推测|汇报及 12|
|ccf-common|权限、继承与证据边界|inherit.py、split_audit.csv|
|ccf-idea-reviewer|strict-idea-review、rubric、calibration 对照概念评估|01 初审，未定案|
|ccf-literature-searcher|原始来源定位、机制与核验范围|02，代码和全文覆盖不齐|
|ccf-idea-optimizer|按替代解释收缩主张|01 判别条件|
|ccf-experiment-designer|预算、负对照、区分测量与计划|08、10、12|
|ccf-research-engineer|实现、继承和局部测试|planes.py、interfaces.py、prepare_bc.py、inventory.py|
|ccf-integrity-auditor|核对历史计数、来源、同父体及不可外推项|12，在线资产完整性待查|


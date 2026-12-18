# 运行索引

所有相对路径位于服务器 v62_wave1/preflight63。各任务启动前按 UUID 或已核对的物理编号确认显存和进程，未使用 .94、.97 GPU0 和 .95 GPU0–2。

- .98 GPU1–3 的 v63_C00_b（2637710）与 .97 GPU1–3 的 v63_C10_b（1560078）已结束，日志 C00_b/run.log、C10_b/run.log，逐卡 steps_rank*.jsonl。失败回执在 *_a。启动命令 bash cpt.sh C00 b cpt_b.py 和 bash cpt.sh C10 b cpt_b.py。恢复复核在 .97 的 C00_restore、C10_restore。
- .98 GPU0 v63_cache0，.95 GPU3 v63_cache3，另有两台空闲卡并行缓存。map_*/READY 后复用 FP32 图。v63_cpu 写 map_*/decode.jsonl，cpu.log 记录异常。
- .98 GPU2、3 的 FG0、FG1 完成，FG0.log 和 FG1.log。三个整卷队列 v63_fgq1/2/3 的启动 PID 为 2642393、2642405、2642417。分卷日志 FG*_*_*.log。FN0/1 在 .97 GPU3，fn.log。
- 后续 C00/C10 优先同节点三卡各一组，启动时重新检查空闲情况。其余 FG/FN/D 变体推迟到 Wave 2 后。

## 新增 2k

.98 GPU0 v63_N0_2k PID 2643454，.97 GPU1–3 v63_N1_2k、v63_N2_2k、v63_N3_2k，启动 PID 1573352、1573365、1573372。入口 bash start2k.sh。日志与会话同名，后缀 .log。

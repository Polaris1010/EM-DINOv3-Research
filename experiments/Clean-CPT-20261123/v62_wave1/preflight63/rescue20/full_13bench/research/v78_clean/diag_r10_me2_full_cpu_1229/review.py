from flow import *
cc={"ccf-humanization":"6BB73C11D53D2D7905B26159C1AEBBFAF2CF90E4087979C8AAE6A24A55F35E43","ccf-common":"6F64B45B827BC7CA556C34DCFEEF0E236A088062EBBBFDF7AF19A71A2FBCA2D5","ccf-idea-reviewer":"ED33F548DC16C3B455D66559751E56263285ADE7902C30E9D02D8838DF759FF8","ccf-idea-optimizer":"80172521B8BFAC53B3A83BB81B860A06BA3507E6F162CE955BE31D8B74AC2C84","ccf-integrity-auditor":"3C335B5C1A677387C643AB6B710A5E6651822948D4C80438E1C0561250D0B478","ccf-experiment-designer":"7A5CD8512984024697F53681A432973E96A7607569A6F805042C3CFB33D8F476","ccf-literature-searcher":"32ED42606C06CBCB6712A38834277BD26CF2E42BDB3D28853DF7C7616B6E056F","ccf-research-engineer":"0453BC478097D28F24069E333A9BA0FCA46DF694FCC12F282E3686441A2F128D","ccf-pipeline-orchestrator":"322F250A7F4CB98A246F8E24861D1958066974DDD60EEBC4CC8B5A5E21B559D6"}
F=X/'audit/stage_reviews.jsonl'
def review(stage,claim,evidence,alt,decision,scope='内部验证限定',status='PASS'):
 if F.exists() and any(json.loads(x)['stage']==stage for x in F.read_text().splitlines()):return
 with F.open('a') as f:
  f.write(json.dumps(dict(stage=stage,time=time.time(),source='E:/mira_website_demo/tmp/ccfa_read_1215/<module>/SKILL.md',version='0.13.0',module_hashes=cc,claim=claim,evidence=evidence,alternative=alt,decision=decision,boundary=scope,status=status,review='single integrated review'),ensure_ascii=False)+'\n')
if __name__=='__main__':
 review('S0','同批概率、固定网格、8 来源等权。原始 88 + 增量 22 键。','PREV original_8/inputs.csv, inputs_zib.csv, supplement/track_b_mitoem2_postproc.csv, SEAL/ALL_DONE, audit/source_versions.json','H-15 来自历史复用链。缓存与签名不一致则停止该键。','SHA 对齐后逐键处理。只读内部 11 val。')
 review('S1','核对 BC 批处理而非函数默认值，按实际部署定义 V0。','reference/bc_watershed.py process_folder、PREV/run.py、论文 Automated post-processing、R7 infer.py','B2 与 M64 使用等价库函数仍可能有编号与平局差。B1 和 V0 分区未必一致。','比较首体素顺序、分区和评分字段。禁止归因给 D 单变量。')
 review('S2','在相同初清理下独立识别 500 清理与强制精修的条件增量。','flow.py tests()、reference/refine_instances.py、mask_cc3d.py、audit/source_versions.json','交换 ID 可改变冲突归属，两组预测支持域不同。','原 ID 膨胀，严格小于才删，体素 EDT，不以 GT 产生支持域。')

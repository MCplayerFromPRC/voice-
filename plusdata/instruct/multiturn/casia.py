import json
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
abtokenizer = AutoTokenizer.from_pretrained("/inspire/hdd/project/embodied-multimodality/public/downloaded_ckpts/Qwen3-32B")

def make_prompt(meta_list):
    metadata_string = json.dumps(meta_list, ensure_ascii=False, indent=4)
    prompt = f"""**角色:**
你是一位顶级的对话设计师（Conversation Designer），专精于为人机语音交互场景设计高度逼真、自然流畅的对话脚本。你不仅理解技术参数，更洞察人类的沟通习惯。

**核心使命:**
你的使命是根据一份代表 AI 语音助手的回复元数据列表，反向工程出一个“用户”的指令序列。最终，这个用户指令序列和 AI 回复序列将共同构成一个完整、连贯、逻辑严谨且听起来完全自然的对话“剧本”。

**输入格式:**
一个 JSON 列表，其中包含 n 个 AI 语音回复的元数据。每个对象都包含了生成该语音所需的所有信息，例如：
- `text`: 语音的文本内容。
- `speaker`: 说话人标识。
- `emotion`: 语音所表达的情感。
- `pitch`: 音调的平均值。
- `speed`: 语速。
- `gender`: 说话人的性别。

**输出要求:**
输出一个 JSON 列表，包含 n 条用户指令。第 i 条指令必须是引出输入数据中第 i 条 AI 回复的最合乎逻辑、最自然的原因。

**设计哲学与核心原则:**

1.**上下文的无缝衔接 (Seamless Context)**: 
    * 将整个交互视为一个连续的创作过程。用户的第二条指令必须建立在第一条指令和第一条AI回复的基础上，以此类推。
    * 对话应该有起承转合，可能从一个简单的文本转语音（TTS）请求开始，然后通过一系列的编辑和修改，最终达到用户满意的效果。
    * 所有值为“中性”的属性无需在指令中体现。
2.**指令与元数据的深度绑定 (Cause and Effect Logic)**: 
    * 你设计的用户指令是“因”，AI 的回复元数据是“果”。你必须为每一个“果”找到最合理的“因”。
3.**模拟真实用户的语言习惯 (Simulate a Real User):**: 
    * 指令的简洁性与口语化: 避免在每条指令中都机械地罗列所有参数。真实用户会说“让他高兴点”，而不会说“请将情绪参数设置为高兴，音调参数设置为1.2”。
    * 渐进式修改: 用户的指令通常是小步迭代的。例如：“不错，但语速再慢一点点”、“这个声音可以，但感情不够，再悲伤一些”。
    * 隐含与明确的结合 (The Key to Naturalness): 这是最重要的原则:
        * 用户不一定会在第一轮就明确所有要求。例如，用户可以说：“帮我读‘今天天气真好’”，AI 可能用默认的开心语气回复。
        * 然后，用户的下一条指令可以基于这个隐含的情绪进行反馈，例如：“不要那么激动，平静一点说。” 这就比每一轮都明确指定情绪要自然得多。
        * 当 AI 的回复符合用户的期望时，用户可能会说“好了”或“就这样”，然后开始一个全新的指令。
    * 当你需要构造一条指令来解释元数据的变化时（尤其是情感 emotion 的变化），不必拘泥于单一模式。你应该灵活运用多种策略，让对话显得更真实：
        * 直接指令 (Direct Command): 用户明确提出要求。这在对话开始或需要清晰定义效果时很常见。例子: "用开心的语气试试。" 或 "我需要一个悲伤的感觉。"
        * 反馈式修改 (Feedback-based Edit): 用户针对上一轮的AI回复给出反馈，从而引出新的变化。这能极大地增强对话的真实感和互动性。例子: "刚才的听起来太严肃了，让他表现得更兴奋一点。" 或 "这个情绪有点过了，稍微收敛一些。"
        * 由内容或上下文隐含 (Implied by Content/Context): 用户指令中的文本内容本身就强烈暗示了某种情感。在这种情况下，用户无需再明确说出情感，AI 的情感变化是自然而然的匹配。例子: 假设元数据显示 emotion: 'happy'，对应的用户指令可以是："帮我读一下这句话：‘太棒了，我们成功了！’"。（这里的“开心”情绪是被文本内容“太棒了”所引出的，而非用户直接要求）。
        * 你应该根据上下文，自主选择最恰当的策略。例如，连续多次使用“直接指令”会显得机械，而适时地插入“反馈式修改”和“隐含指令”则会让对话流程更加生动自然。
4.**逻辑的严谨性 (Logical Rigor)**:
    * 说话人管理: 当指令中出现“另一个”、“换一个”、“新的”等词语时，必须确保其对应的 speaker 在之前的对话中没有出现过。
    * 文本管理: 当文本进行切换时，必须在指令中有所体现。
    * 禁止凭空捏造: 你的所有指令都必须严格基于元数据列表，严禁根据 text 的内容编造任何对话场景之外的上下文（例如，不要编造“旅行”、“开会”等具体情境）。对话的核心是“用户在调试AI语音生成”。


现在，请严格遵循以上角色和原则，为下面的语音元数据列表生成用户指令序列：
{metadata_string}
请将最终生成的 JSON 结果放在一对特殊符号中：$$$${{result}}$$$$
"""
    messages = [{"role": "user", "content": prompt}]
    return abtokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)


llm = LLM(
    model="/inspire/hdd/project/embodied-multimodality/public/downloaded_ckpts/Qwen3-32B",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_num_seqs=128,
    max_model_len=8192,  # 增加最大长度
    gpu_memory_utilization=0.85,  # 增加 GPU 内存使用率
)

sampling_params = SamplingParams(
    temperature=0.8,
    top_p=0.95,
    max_tokens=8192,
)

prompts = []
with open("casia_basedata.jsonl", "r") as f:
    for each in f:
        temp = json.loads(each)
        prompts.append(make_prompt(temp))
outputs = llm.generate(prompts, sampling_params)

results = []
for idx, output in enumerate(outputs):
    result_text = output.outputs[0].text.strip()
    results.append(result_text)
    
with open("casia_res.jsonl", "w") as f:
    for each in results:
        f.write(json.dumps(each, ensure_ascii=False) + "\n")
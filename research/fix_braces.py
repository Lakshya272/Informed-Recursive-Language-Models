with open('rlm/utils/prompts.py', 'r', encoding='utf-8') as f:
    content = f.read()

start = content.find('_CONTRACT_TEMPLATE = textwrap.dedent(')
end = content.find('CONTRACT_RLM_DEPTH1_PROMPT = (')

old_block = content[start:end]

# Replace triple braces with double braces
new_block = old_block
while '{{{' in new_block:
    new_block = new_block.replace('{{{', '{{')
while '}}}' in new_block:
    new_block = new_block.replace('}}}', '}}')

new_content = content[:start] + new_block + content[end:]
with open('rlm/utils/prompts.py', 'w', encoding='utf-8') as f:
    f.write(new_content)

print('Triple braces converted to double braces!')

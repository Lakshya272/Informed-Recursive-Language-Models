with open('rlm/utils/prompts.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace any single {i}, {query}, {section}, {header}, {content} with double braces in _CONTRACT_TEMPLATE
start = content.find('_CONTRACT_TEMPLATE = textwrap.dedent(')
end = content.find('CONTRACT_RLM_DEPTH1_PROMPT = (')

old_block = content[start:end]

# Replace inside the template
replacements = [
    ('{i}', '{{i}}'),
    ('{query}', '{{query}}'),
    ('{section}', '{{section}}'),
    ('{header}', '{{header}}'),
    ('{content}', '{{content}}'),
    ('{summary}', '{{summary}}'),
    ('{chunk}', '{{chunk}}'),
    ('{chunk_str}', '{{chunk_str}}'),
    ('{buffer}', '{{buffer}}'),
    ('{len(context)}', '{{len(context)}}'),
]

new_block = old_block
for k, v in replacements:
    new_block = new_block.replace(k, v)

new_content = content[:start] + new_block + content[end:]
with open('rlm/utils/prompts.py', 'w', encoding='utf-8') as f:
    f.write(new_content)

print('Prompts successfully repaired!')

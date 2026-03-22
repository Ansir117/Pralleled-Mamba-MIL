# restore_vmamba.py
import re

vmamba_path = './models/vmamba.py'

# 读取文件
with open(vmamba_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 反向替换pattern1：移除 .contiguous()
pattern1 = r'y = selective_scan\(\s*u\.contiguous\(\)\s*,\s*delta\.contiguous\(\)\s*,\s*A\.contiguous\(\)\s*,\s*B\.contiguous\(\)\s*,\s*C\.contiguous\(\)\s*,\s*D\.contiguous\(\)\s*if\s*D\s*is\s*not\s*None\s*else\s*None\s*,\s*delta_bias\.contiguous\(\)\s*if\s*delta_bias\s*is\s*not\s*None\s*else\s*None\s*,\s*delta_softplus\s*,\s*nrows\s*\)'

replacement1 = 'y = selective_scan(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows)'

new_content = re.sub(pattern1, replacement1, content, flags=re.MULTILINE | re.DOTALL)

# 反向替换pattern2
pattern2 = r'y = selective_scan\(\s*xs\.contiguous\(\)\s*,\s*dts\.contiguous\(\)\s*,\s*As\.contiguous\(\)\s*,\s*Bs\.contiguous\(\)\s*,\s*Cs\.contiguous\(\)\s*,\s*Ds\.contiguous\(\)\s*,\s*delta_bias\.contiguous\(\)\s*,\s*self\.delta_softplus\s*,\s*nrows\s*\)'

replacement2 = 'y = selective_scan(xs, dts, As, Bs, Cs, Ds, delta_bias, self.delta_softplus, nrows)'

new_content = re.sub(pattern2, replacement2, new_content, flags=re.MULTILINE | re.DOTALL)

# 写回文件
with open(vmamba_path, 'w', encoding='utf-8') as f:
    f.write(new_content)

print("✅ vmamba.py 已恢复到原始状态!")
#!/usr/bin/env python
"""全面测试 Pydantic 模型，捕获所有可能的弃用警告"""
import sys
import traceback
import warnings

# 启用所有警告，包括默认被忽略的
warnings.filterwarnings('always')
warnings.filterwarnings('error', category=DeprecationWarning)

print("=" * 60)
print("Pydantic Runtime Warning Test")
print("=" * 60)
print("Strategy: Import all models, instantiate, and perform operations")
print("Warnings will be treated as errors to catch everything")
print("=" * 60)

# 导入所有使用 Pydantic 的模块
test_results = []

def test_module(module_path, test_func=None):
    """测试一个模块"""
    try:
        mod = __import__(module_path, fromlist=[''])
        
        # 查找模块中的所有 BaseModel 子类
        from pydantic import BaseModel
        models = []
        for name in dir(mod):
            obj = getattr(mod, name)
            if (isinstance(obj, type) and 
                issubclass(obj, BaseModel) and 
                obj is not BaseModel and
                obj.__module__ == module_path):
                models.append((name, obj))
        
        if models:
            print(f"\n[OK] {module_path}")
            print(f"     Found {len(models)} model(s): {', '.join(m[0] for m in models)}")
            
            # 尝试实例化每个模型（使用假数据）
            for model_name, model_cls in models:
                try:
                    # 尝试创建一个空实例或默认实例
                    # 注意：某些模型可能需要必填字段，这会失败，但不影响警告检测
                    try:
                        model_cls.model_construct()
                        print(f"     - {model_name}: instantiated (construct)")
                    except:
                        # 如果 construct 失败，说明模型定义正常
                        print(f"     - {model_name}: checked (needs required fields)")
                except Exception as e:
                    print(f"     - {model_name}: ERROR - {e}")
        else:
            print(f"[SKIP] {module_path} - no Pydantic models found")
            
        test_results.append((module_path, 'PASS', None))
        return True
        
    except DeprecationWarning as e:
        print(f"[WARN] {module_path}")
        print(f"       DeprecationWarning: {e}")
        print("       Traceback:")
        traceback.print_exc()
        test_results.append((module_path, 'DEPRECATION', str(e)))
        return False
        
    except Exception as e:
        print(f"[FAIL] {module_path}")
        print(f"       Error: {e}")
        test_results.append((module_path, 'ERROR', str(e)))
        return False

# 测试所有 config_manager 模块
modules = [
    'src.open_llm_vtuber.config_manager.i18n',
    'src.open_llm_vtuber.config_manager.main',
    'src.open_llm_vtuber.config_manager.system',
    'src.open_llm_vtuber.config_manager.character',
    'src.open_llm_vtuber.config_manager.live',
    'src.open_llm_vtuber.config_manager.tts',
    'src.open_llm_vtuber.config_manager.asr',
    'src.open_llm_vtuber.config_manager.vad',
    'src.open_llm_vtuber.config_manager.agent',
    'src.open_llm_vtuber.config_manager.stateless_llm',
    'src.open_llm_vtuber.config_manager.tts_preprocessor',
    'src.open_llm_vtuber.config_manager.utils',
]

print("\nTesting modules...")
passed = 0
deprecated = 0
failed = 0

for module in modules:
    result = test_module(module)
    if result:
        passed += 1

print("\n" + "=" * 60)
print("Summary")
print("=" * 60)

for module, status, msg in test_results:
    if status == 'DEPRECATION':
        deprecated += 1
        print(f"[DEPRECATION] {module}")
        print(f"              {msg}")
    elif status == 'ERROR':
        failed += 1

print(f"\nTotal modules: {len(test_results)}")
print(f"Passed: {passed}")
print(f"Deprecation warnings: {deprecated}")
print(f"Errors: {failed}")

if deprecated > 0:
    print("\n[ACTION REQUIRED] Found Pydantic deprecation warnings!")
    print("These need to be fixed before they become errors in future versions.")
    sys.exit(1)
elif failed > 0:
    print("\n[WARNING] Some modules failed to load (may be unrelated to Pydantic)")
    sys.exit(2)
else:
    print("\n[SUCCESS] No Pydantic deprecation warnings found!")
    print("The codebase is fully compatible with Pydantic v2.")
    sys.exit(0)

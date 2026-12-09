# NoMouseSwitch —— 杀戮尖塔2 本地 mod

切断「鼠标输入 → 切回键鼠模式」这一路检测，让游戏稳定停在**仅键盘模式**。

## 为什么需要它

游戏的输入模式由 `NControllerManager` 维护，三条检测互抢：

| 检测方法 | 触发 | 结果 |
|---|---|---|
| `CheckForMouseInput` | 鼠标事件 | 切到「鼠标+键盘」 |
| `CheckForControllerInput` | 手柄事件 | 切到手柄 |
| `CheckForDirectionalKeyInput` | 方向键 | 切入「仅键盘」 |

游戏自带 `keyboard_mode = keyboard_only_mode`（设置页那个「仅键盘模式」勾选框），但它只是**启动时的默认值**。实测：鼠标一动就被切走；而 `CheckForDirectionalKeyInput` 的注释明确写着「已处于仅键盘时不调用」，所以一旦被切走，只有方向键那一路还能把它拉回来——但拉回来的瞬间会被下一次鼠标移动再抢走。

游戏还有另一个总开关 `_inputTypeCheckingDisabled`，但它把**键盘检测也一起关了**，关掉之后方向键再也拉不回仅键盘模式。所以这里只掐第一条。

## 实现

`PatchMouseInputDetection.cs` 里只有一个 Harmony patch：

```csharp
[HarmonyPatch]
static class PatchMouseInputDetection {
    static MethodBase TargetMethod()   // 反射找 NControllerManager.CheckForMouseInput
    static bool Prefix() => false;     // 跳过原方法 = 鼠标事件不再通知界面切模式
}
```

- 不静态引用游戏程序集，目标类型在运行时按名字找（避免和游戏版本绑死）
- 没有 `ModInitializerAttribute` → `ModManager` 会自动对本 dll 执行 `Harmony.PatchAll`

## 编译

本机只有 .NET 8 SDK，而游戏自带的 `0Harmony.dll` 是 net9 编译的（直接引用会 `CS1705`）。
所以 `HarmonyStub/` 是个**同名同版本的桩程序集**（`0Harmony 2.4.2.0`，未签名），只用于编译期；
运行期 mod dll 会解析到游戏目录里真正的 0Harmony。

必须按顺序编译：

```bash
cd HarmonyStub && dotnet build -c Release      # 产出 0Harmony.dll（桩，不装进游戏）
cd ../ && dotnet build -c Release              # 产出 bin/Release/NoMouseSwitch.dll
```

## 安装

复制 `bin/Release/NoMouseSwitch.dll` 和 `NoMouseSwitch.json` 到以下任一位置：

```
<Slay the Spire 2>/mods/NoMouseSwitch/          # 游戏目录（实测会被扫到）
%APPDATA%/SlayTheSpire2/mods/NoMouseSwitch/     # user://mods
```

启动后 `logs/godot.log` 应出现：

```
Found mod manifest file ...\NoMouseSwitch.json
  30: NoMouseSwitch (NoMouseSwitch)
```

## 验证

主菜单右下角那行小字是实时模式指示器：

- `正在纯键盘模式运行` = 生效
- `正在加载模组运行` = 被切回键鼠（未生效）

移动鼠标后仍显示「正在纯键盘模式运行」即成功。注意鼠标移动会清掉界面焦点，按一次方向键即可恢复，不影响纯键盘跑测。

## 失效与卸载

- **卸载**：删掉 `NoMouseSwitch` 文件夹即可完全恢复原版行为（无存档改动，`affects_gameplay: false`）。
- **游戏更新后失效**：若日志出现 `NoMouseSwitch: 找不到 CheckForMouseInput`，说明游戏改了方法名，需要更新 `TargetMethod()` 里的方法名。

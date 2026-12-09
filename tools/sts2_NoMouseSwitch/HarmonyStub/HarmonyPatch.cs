// 编译期桩：只为了让 mod 能在 .NET 8 SDK 下编译（游戏自带的 0Harmony 是 net9 编译的，
// net8 项目直接引用会 CS1705）。
//
// 运行期不会用这个 dll：mod 的 dll 只按「程序集名 0Harmony + 版本 2.4.2.0 + 未签名」
// 去解析，游戏目录里那份真正的 0Harmony 会被优先加载。所以这里只声明用得到的类型。
//
// ===== 类名必须是 HarmonyPatch，不能是 HarmonyPatchAttribute =====
// 真 0Harmony 里这个特性叫 `HarmonyLib.HarmonyPatch`，**刻意省掉 Attribute 后缀**。
// C# 的 `[HarmonyPatch]` 编译期会先找 `HarmonyPatch`、找不到再退回 `HarmonyPatchAttribute`，
// 所以两种写法都能编过 —— 但如果桩写成带后缀的，生成的 IL 引用
// `HarmonyLib.HarmonyPatchAttribute`，运行期真库没这个类型，mod 加载直接：
//     TypeLoadException: Could not load type 'HarmonyLib.HarmonyPatchAttribute'
// 2026-12-08 实际踩过一次，写成后缀版会让整个 mod 静默失效。
using System;

namespace HarmonyLib
{
    [AttributeUsage(AttributeTargets.Class | AttributeTargets.Method, AllowMultiple = true)]
    public class HarmonyPatch : Attribute
    {
        public HarmonyPatch() { }
    }
}

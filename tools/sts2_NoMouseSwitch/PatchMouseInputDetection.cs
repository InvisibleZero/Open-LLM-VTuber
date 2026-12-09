// 杀戮尖塔2 本地 mod：切断「鼠标输入 → 切回键鼠模式」这一路检测。
//
// 背景（2026-12-08 实测）：
//   游戏的输入模式由 NControllerManager 维护，三条检测互抢：
//       CheckForMouseInput          鼠标事件      → 切到「鼠标+键盘」
//       CheckForControllerInput     手柄事件      → 切到手柄
//       CheckForDirectionalKeyInput 方向键        → 切入「仅键盘」（注释明确写：已处于仅键盘时不调用）
//   所以只要掐掉第一条，用键盘就永远停在「仅键盘」模式。
//
// 为什么只掐第一条、不碰全局开关：
//   游戏自带 _inputTypeCheckingDisabled（输入类型检测总开关），但它连键盘检测一起关，
//   关掉之后方向键就再也拉不回仅键盘模式了。这里只针对鼠标，键盘那一路保持原样。
//
// 加载方式：
//   本 mod 没有 ModInitializer，ModManager 会自动对本 dll 执行 Harmony.PatchAll。
//   放 <Slay the Spire 2>/mods/NoMouseSwitch/ 下即可，删文件夹即完全恢复。

using System;
using System.Reflection;
using HarmonyLib;

namespace NoMouseSwitch
{
    [HarmonyPatch]
    public static class PatchMouseInputDetection
    {
        private const string TargetTypeName =
            "MegaCrit.Sts2.Core.Nodes.CommonUi.NControllerManager";

        /// <summary>Harmony 用这个定位目标方法（不静态引用游戏程序集，避免版本绑定）。</summary>
        private static MethodBase TargetMethod()
        {
            Type target = null;

            foreach (Assembly asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                target = asm.GetType(TargetTypeName, throwOnError: false);
                if (target != null) break;
            }

            if (target == null)
                target = Type.GetType(TargetTypeName + ", sts2", throwOnError: false);

            if (target == null)
                throw new MissingMemberException(
                    "NoMouseSwitch: 找不到 " + TargetTypeName + "，可能是游戏版本变了");

            MethodInfo method = target.GetMethod(
                "CheckForMouseInput",
                BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);

            if (method == null)
                throw new MissingMethodException(
                    "NoMouseSwitch: 找不到 CheckForMouseInput，可能是游戏版本变了");

            return method;
        }

        /// <summary>
        /// 返回 false = 整段跳过原方法，鼠标事件不再通知界面「现在在用鼠标」。
        /// 键盘检测（CheckForDirectionalKeyInput）不受影响。
        /// </summary>
        private static bool Prefix() => false;
    }
}

// 编译期桩：只为了让 mod 能在 .NET 8 SDK 下编译（游戏自带的 0Harmony 是 net9 编译的，
// net8 项目直接引用会 CS1705）。
//
// 运行期不会用这个 dll：mod 的 dll 只按「程序集名 0Harmony + 版本 2.4.2.0 + 未签名」
// 去解析，游戏目录里那份真正的 0Harmony 会被优先加载。所以这里只声明用得到的类型。
using System;

namespace HarmonyLib
{
    [AttributeUsage(AttributeTargets.Class | AttributeTargets.Method, AllowMultiple = true)]
    public class HarmonyPatchAttribute : Attribute
    {
        public HarmonyPatchAttribute() { }
    }
}

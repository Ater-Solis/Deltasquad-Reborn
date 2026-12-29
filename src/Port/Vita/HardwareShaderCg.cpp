// Native PS Vita Cg translator for Xbox vs.1.x / ps.1.x hardware shaders (compiled by SceShaccCg into SceGxmProgram).
#include "HardwareShaderCg.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <vector>

namespace {

struct FLine
{
    std::string Op;
    std::vector<std::string> Args;
};

unsigned GInputs = 0;

std::string StripBlockComments(std::string Text)
{
    size_t Start;
    while ((Start = Text.find("/*")) != std::string::npos)
    {
        const size_t End = Text.find("*/", Start + 2);
        if (End == std::string::npos)
            return Text.substr(0, Start);
        Text.erase(Start, End + 2 - Start);
    }
    return Text;
}

std::string ExpandMacros(std::string Text, const std::string& Macros)
{
    size_t Open = 0;
    while ((Open = Text.find('{', Open)) != std::string::npos)
    {
        const size_t Close = Text.find('}', Open);
        if (Close == std::string::npos)
            break;
        const std::string Key = Text.substr(Open, Close + 1 - Open);
        const size_t Found = Macros.find(Key);
        if (Found == std::string::npos)
        {
            Open = Close + 1;
            continue;
        }
        const size_t Begin = Found + Key.size();
        const size_t Next = Macros.find('{', Begin);
        const std::string Block = Macros.substr(Begin, Next == std::string::npos ? std::string::npos : Next - Begin);
        Text.replace(Open, Close + 1 - Open, Block);
        Open += Block.size();
    }
    return Text;
}

std::vector<FLine> ParseLines(const std::string& Source)
{
    std::vector<FLine> Lines;
    std::istringstream Stream(StripBlockComments(Source));
    std::string Raw;
    while (std::getline(Stream, Raw))
    {
        for (const char* Marker : {";", "//"})
        {
            const size_t Found = Raw.find(Marker);
            if (Found != std::string::npos)
                Raw.resize(Found);
        }
        size_t Begin = 0;
        while (Begin < Raw.size() && (isspace(static_cast<unsigned char>(Raw[Begin])) || Raw[Begin] == '+'))
            Begin++;
        size_t OpEnd = Begin;
        while (OpEnd < Raw.size() && !isspace(static_cast<unsigned char>(Raw[OpEnd])))
            OpEnd++;
        if (OpEnd == Begin)
            continue;
        FLine Line;
        Line.Op = Raw.substr(Begin, OpEnd - Begin);
        std::string Arg;
        for (size_t i = OpEnd; i <= Raw.size(); i++)
        {
            const char C = i < Raw.size() ? Raw[i] : ',';
            if (C == ',')
            {
                if (!Arg.empty())
                    Line.Args.push_back(Arg);
                Arg.clear();
            }
            else if (!isspace(static_cast<unsigned char>(C)))
                Arg += static_cast<char>(tolower(static_cast<unsigned char>(C)));
        }
        Lines.push_back(Line);
    }
    return Lines;
}

bool IsNumber(const std::string& Text)
{
    if (Text.empty())
        return false;
    for (char C : Text)
    {
        if (!isdigit(static_cast<unsigned char>(C)))
            return false;
    }
    return true;
}

bool UsesIdent(const std::string& Text, const std::string& Ident)
{
    const auto IsWord = [](char C) { return isalnum(static_cast<unsigned char>(C)) || C == '_'; };
    size_t At = 0;
    while ((At = Text.find(Ident, At)) != std::string::npos)
    {
        const bool LeftOk = At == 0 || !IsWord(Text[At - 1]);
        const size_t End = At + Ident.size();
        const bool RightOk = End >= Text.size() || !IsWord(Text[End]);
        if (LeftOk && RightOk)
            return true;
        At = End;
    }
    return false;
}

std::string Clamp01(const std::string& Expression)
{
    return "saturate(" + Expression + ")";
}

std::string RegisterExpression(const std::string& Name, bool bPixel)
{
    if (bPixel)
    {
        if (Name == "zero") return "float4(0.0, 0.0, 0.0, 0.0)";
        if (Name == "fog") return "float4(0.0, 0.0, 0.0, 1.0)";
        if (Name == "sum") return "(r0 + vd1)";
        if (Name == "prod") return "xfcProd";
    }
    if (Name.size() < 2 || !IsNumber(Name.substr(1)))
        return std::string();
    const int Index = atoi(Name.c_str() + 1);
    const std::string N = std::to_string(Index);
    switch (Name[0])
    {
    case 'r': return Index < 12 ? "r" + N : std::string();
    case 'c':
        if (Index >= (bPixel ? 8 : 96))
            return std::string();
        return bPixel ? "C" + N : "c[" + N + "]";
    case 'v':
        if (bPixel)
            return Index < 2 ? "vd" + N : std::string();
        if (Index >= 16)
            return std::string();
        GInputs |= 1u << Index;
        return "a_v" + N;
    case 't': return bPixel && Index < 4 ? "t" + N : std::string();
    default: return std::string();
    }
}

std::string SourceExpression(std::string Text, bool bPixel)
{
    bool bNegate = false, bInvert = false;
    if (Text.compare(0, 2, "1-") == 0)
    {
        bInvert = true;
        Text.erase(0, 2);
    }
    if (!Text.empty() && Text[0] == '-')
    {
        bNegate = true;
        Text.erase(0, 1);
    }

    std::string Swizzle;
    const size_t Dot = Text.find('.');
    if (Dot != std::string::npos)
    {
        Swizzle = Text.substr(Dot + 1);
        Text.resize(Dot);
    }
    if (Swizzle.size() > 4)
        return std::string();
    for (char& C : Swizzle)
    {
        const char* Found = strchr("xyzwrgba", C);
        if (!Found || !C)
            return std::string();
        C = "xyzwxyzw"[Found - "xyzwrgba"];
    }

    bool bBias = false, bBx2 = false, bSat = false;
    const size_t Under = Text.find('_');
    if (Under != std::string::npos)
    {
        const std::string Modifier = Text.substr(Under + 1);
        Text.resize(Under);
        if (Modifier == "bias")
            bBias = true;
        else if (Modifier == "bx2")
            bBx2 = true;
        else if (Modifier == "sat")
            bSat = true;
        else
            return std::string();
    }

    if (Text.size() > 3 && Text.compare(0, 2, "c[") == 0 && Text.back() == ']' && IsNumber(Text.substr(2, Text.size() - 3)))
        Text = "c" + Text.substr(2, Text.size() - 3);

    std::string Result = RegisterExpression(Text, bPixel);
    if (Result.empty())
        return Result;
    if (!Swizzle.empty())
    {
        while (Swizzle.size() < 4)
            Swizzle += Swizzle.back();
        Result = "(" + Result + ")." + Swizzle;
    }
    if (bSat)
        Result = Clamp01(Result);
    if (bBias)
        Result = "(" + Result + " - float4(0.5, 0.5, 0.5, 0.5))";
    if (bBx2)
        Result = "(2.0 * (" + Result + " - float4(0.5, 0.5, 0.5, 0.5)))";
    if (bNegate)
        Result = "(-" + Result + ")";
    if (bInvert)
        Result = "(float4(1.0, 1.0, 1.0, 1.0) - " + Result + ")";
    return Result;
}

bool NormaliseMask(std::string& Mask)
{
    for (char& C : Mask)
    {
        const char* Found = strchr("xyzwrgba", C);
        if (!Found || !C)
            return false;
        C = "xyzwxyzw"[Found - "xyzwrgba"];
    }
    return true;
}

bool ParseDestination(const std::string& Text, bool bPixel, std::string& Name, std::string& Mask)
{
    std::string Reg = Text;
    Mask.clear();
    const size_t Dot = Reg.find('.');
    if (Dot != std::string::npos)
    {
        Mask = Reg.substr(Dot + 1);
        Reg.resize(Dot);
    }
    if (!NormaliseMask(Mask))
        return false;
    if (Reg.size() >= 2 && Reg[0] == 'r' && IsNumber(Reg.substr(1)) && atoi(Reg.c_str() + 1) < 12)
    {
        Name = "r" + std::to_string(atoi(Reg.c_str() + 1));
        return true;
    }
    if (bPixel)
        return false;
    if (Reg == "opos") Name = "oPos";
    else if (Reg == "od0") Name = "vd0";
    else if (Reg == "od1") Name = "vd1";
    else if (Reg == "ot0") Name = "vt0";
    else if (Reg == "ot1") Name = "vt1";
    else if (Reg == "ot2") Name = "vt2";
    else if (Reg == "ot3") Name = "vt3";
    else if (Reg == "ofog") Name = "unusedFog";
    else if (Reg == "opts") Name = "unusedPts";
    else return false;
    return true;
}

std::string InstructionExpression(const std::string& Op, const std::vector<std::string>& S, bool bPixel)
{
    const size_t N = S.size();
    if (Op == "mov" && N == 1) return S[0];
    if (Op == "add" && N == 2) return S[0] + " + " + S[1];
    if (Op == "sub" && N == 2) return S[0] + " - " + S[1];
    if (Op == "mul" && N == 2) return S[0] + " * " + S[1];
    if (Op == "mad" && N == 3) return S[0] + " * " + S[1] + " + " + S[2];
    if (Op == "dp3" && N == 2) return "float4(dot((" + S[0] + ").xyz, (" + S[1] + ").xyz))";
    if (bPixel)
    {
        if (Op == "lrp" && N == 3) return "lerp(" + S[2] + ", " + S[1] + ", " + S[0] + ")";
        if (Op == "cnd" && N == 3) return "((" + S[0] + ").w > 0.5 ? " + S[1] + " : " + S[2] + ")";
        return std::string();
    }
    if (Op == "dp4" && N == 2) return "float4(dot(" + S[0] + ", " + S[1] + "))";
    if (Op == "min" && N == 2) return "min(" + S[0] + ", " + S[1] + ")";
    if (Op == "max" && N == 2) return "max(" + S[0] + ", " + S[1] + ")";
    if (Op == "rcp" && N == 1) return "float4(1.0 / (" + S[0] + ").x)";
    if (Op == "rsq" && N == 1) return "float4(rsqrt(max(abs((" + S[0] + ").x), 1e-12)))";
    if (Op == "frc" && N == 1) return "frac(" + S[0] + ")";
    if (Op == "sge" && N == 2) return "step(" + S[1] + ", " + S[0] + ")";
    if (Op == "slt" && N == 2) return "(float4(1.0, 1.0, 1.0, 1.0) - step(" + S[1] + ", " + S[0] + "))";
    return std::string();
}

void WriteAssignment(std::string& Body, const std::string& Name, const std::string& Mask, const std::string& Expression)
{
    if (Mask.empty())
        Body += "    " + Name + " = " + Expression + ";\n";
    else
        Body += "    " + Name + "." + Mask + " = (" + Expression + ")." + Mask + ";\n";
}

bool TranslateMatrixMacro(const FLine& Line, std::string& Body)
{
    const int Rows = Line.Op == "m3x3" || Line.Op == "m4x3" ? 3 : 4;
    const bool bThreeSource = Line.Op == "m3x3";
    if (Line.Args.size() != 3 || Line.Args[2].size() < 2 || Line.Args[2][0] != 'c' || !IsNumber(Line.Args[2].substr(1)))
        return false;
    std::string Name, Mask;
    if (!ParseDestination(Line.Args[0], false, Name, Mask) || !Mask.empty())
        return false;
    const std::string Source = SourceExpression(Line.Args[1], false);
    if (Source.empty())
        return false;
    const int First = atoi(Line.Args[2].c_str() + 1);
    if (First + Rows > 96)
        return false;
    static const char* const Components[4] = {"x", "y", "z", "w"};
    for (int Row = 0; Row < Rows; Row++)
    {
        const std::string Constant = "c[" + std::to_string(First + Row) + "]";
        const std::string Dot = bThreeSource ? "dot((" + Source + ").xyz, " + Constant + ".xyz)" : "dot(" + Source + ", " + Constant + ")";
        Body += "    " + Name + "." + Components[Row] + " = " + Dot + ";\n";
    }
    return true;
}

bool TranslateVertex(const std::string& Text, std::string& Body)
{
    bool bHeader = false;
    for (const FLine& Line : ParseLines(Text))
    {
        if (Line.Op.compare(0, 3, "vs.") == 0 || Line.Op.compare(0, 4, "xvs.") == 0)
        {
            if (Line.Op.compare(0, 5, "vs.1.") != 0 && Line.Op.compare(0, 6, "xvs.1.") != 0)
                return false;
            bHeader = true;
            continue;
        }
        if (Line.Op.find('{') != std::string::npos)
            return false;
        if (Line.Op == "m4x4" || Line.Op == "m4x3" || Line.Op == "m3x3")
        {
            if (!TranslateMatrixMacro(Line, Body))
                return false;
            continue;
        }
        if (Line.Args.size() < 2)
            return false;
        std::string Name, Mask;
        if (!ParseDestination(Line.Args[0], false, Name, Mask))
            return false;
        std::vector<std::string> Sources;
        for (size_t i = 1; i < Line.Args.size(); i++)
        {
            Sources.push_back(SourceExpression(Line.Args[i], false));
            if (Sources.back().empty())
                return false;
        }
        const std::string Expression = InstructionExpression(Line.Op, Sources, false);
        if (Expression.empty())
            return false;
        WriteAssignment(Body, Name, Mask, Expression);
    }
    return bHeader;
}

int TextureStage(const std::string& Text)
{
    return Text.size() == 2 && Text[0] == 't' && Text[1] >= '0' && Text[1] <= '3' ? Text[1] - '0' : -1;
}

std::string Sample2D(const std::string& N, const std::string& Coord)
{
    return "tex2D(s" + N + ", (" + Coord + ") * u_ts[" + N + "].xy)";
}

std::string Decode(const std::string& N, int Stage, unsigned SignedStages)
{
    if (!(SignedStages & (1u << Stage)))
        return std::string();
    return "    t" + N + " = max((t" + N + " * 255.0 - 128.0) / 127.0, -1.0);\n";
}

bool TranslatePixel(const std::string& Text, unsigned CubeStages, unsigned SignedStages, std::string& Body)
{
    static const char* const Components[4] = {"x", "y", "z", "w"};
    bool bHeader = false;
    int Pads = 0;
    for (const FLine& Line : ParseLines(Text))
    {
        if (Line.Op.compare(0, 3, "ps.") == 0 || Line.Op.compare(0, 4, "xps.") == 0)
        {
            if (Line.Op.compare(0, 5, "ps.1.") != 0 && Line.Op.compare(0, 6, "xps.1.") != 0)
                return false;
            bHeader = true;
            continue;
        }
        if (Line.Op == "def")
        {
            if (Line.Args.size() != 5 || Line.Args[0].size() < 2 || Line.Args[0][0] != 'c' || !IsNumber(Line.Args[0].substr(1)) || atoi(Line.Args[0].c_str() + 1) >= 8)
                return false;
            Body += "    C" + Line.Args[0].substr(1) + " = float4(float(" + Line.Args[1] + "), float(" + Line.Args[2] + "), float(" + Line.Args[3] + "), float(" + Line.Args[4] + "));\n";
            continue;
        }
        if (Line.Op == "tex")
        {
            const int Stage = Line.Args.size() == 1 ? TextureStage(Line.Args[0]) : -1;
            if (Stage < 0)
                return false;
            const std::string N = std::to_string(Stage);
            if (CubeStages & (1u << Stage))
                Body += "    t" + N + " = texCUBE(s" + N + ", vt" + N + ".xyz);\n";
            else
                Body += "    t" + N + " = " + Sample2D(N, "vt" + N + ".xy") + ";\n";
            Body += Decode(N, Stage, SignedStages);
            continue;
        }
        if (Line.Op == "texbem")
        {
            const int Stage = Line.Args.size() == 2 ? TextureStage(Line.Args[0]) : -1;
            const int From = Line.Args.size() == 2 ? TextureStage(Line.Args[1]) : -1;
            if (Stage < 0 || From < 0 || From >= Stage || (CubeStages & (1u << Stage)))
                return false;
            const std::string N = std::to_string(Stage), F = std::to_string(From);
            Body += "    t" + N + " = " + Sample2D(N, "vt" + N + ".xy + u_bump." + Components[Stage] + " * t" + F + ".xy") + ";\n";
            Body += Decode(N, Stage, SignedStages);
            continue;
        }
        if (Line.Op == "texm3x2pad" || Line.Op == "texm3x3pad" || Line.Op == "texm3x2tex" || Line.Op == "texm3x3vspec" || Line.Op == "texreg2rgb")
        {
            const int Stage = Line.Args.size() == 2 ? TextureStage(Line.Args[0]) : -1;
            if (Stage < 0)
                return false;
            const std::string Source = SourceExpression(Line.Args[1], true);
            if (Source.empty())
                return false;
            const std::string N = std::to_string(Stage);
            const bool bCube = (CubeStages & (1u << Stage)) != 0;
            const std::string Row = "dot(vt" + N + ".xyz, (" + Source + ").xyz)";
            if (Line.Op == "texreg2rgb")
            {
                if (bCube)
                    Body += "    t" + N + " = texCUBE(s" + N + ", (" + Source + ").xyz);\n";
                else
                    Body += "    t" + N + " = tex2D(s" + N + ", (" + Source + ").xy);\n";
                Body += Decode(N, Stage, SignedStages);
                continue;
            }
            if (Pads > 2)
                return false;
            Body += "    m" + std::to_string(Pads) + " = " + Row + ";\n";
            if (Line.Op == "texm3x2pad" || Line.Op == "texm3x3pad")
            {
                Pads++;
                continue;
            }
            if (Line.Op == "texm3x2tex")
            {
                if (bCube || Pads != 1)
                    return false;
                Body += "    t" + N + " = tex2D(s" + N + ", float2(m0, m1));\n";
            }
            else
            {
                if (!bCube || Pads != 2 || Stage < 2)
                    return false;
                const std::string A = std::to_string(Stage - 2), B = std::to_string(Stage - 1);
                Body += "    { float3 n = float3(m0, m1, m2); float3 e = float3(vt" + A + ".w, vt" + B + ".w, vt" + N + ".w);\n";
                Body += "      t" + N + " = texCUBE(s" + N + ", 2.0 * dot(n, e) / max(dot(n, n), 1e-6) * n - e); }\n";
            }
            Body += Decode(N, Stage, SignedStages);
            Pads = 0;
            continue;
        }
        if (Line.Args.size() < 2)
            return false;

        std::string Op = Line.Op;
        double Scale = 1.0;
        bool bSaturate = false;
        size_t Under;
        while ((Under = Op.rfind('_')) != std::string::npos)
        {
            const std::string Modifier = Op.substr(Under + 1);
            Op.resize(Under);
            if (Modifier == "x2") Scale *= 2.0;
            else if (Modifier == "x4") Scale *= 4.0;
            else if (Modifier == "d2") Scale *= 0.5;
            else if (Modifier == "sat") bSaturate = true;
            else return false;
        }

        if (Op == "xmma" || Op == "xmmc" || Op == "xdm" || Op == "xdd")
        {
            const size_t Dests = Op == "xmma" || Op == "xmmc" ? 3 : 2;
            if (Line.Args.size() != Dests + 4)
                return false;
            std::string S[4];
            for (int i = 0; i < 4; i++)
            {
                S[i] = SourceExpression(Line.Args[Dests + i], true);
                if (S[i].empty())
                    return false;
            }
            const auto Dot = [](const std::string& A, const std::string& B) { return "float4(dot((" + A + ").xyz, (" + B + ").xyz))"; };
            std::string Results[3] = {Op == "xdm" || Op == "xdd" ? Dot(S[0], S[1]) : S[0] + " * " + S[1], Op == "xdd" ? Dot(S[2], S[3]) : S[2] + " * " + S[3], ""};
            Body += "    { float4 p0 = " + Results[0] + "; float4 p1 = " + Results[1] + ";\n";
            Results[0] = "p0";
            Results[1] = "p1";
            Results[2] = Op == "xmma" ? "p0 + p1" : "(r0.w > 0.5 ? p1 : p0)";
            for (size_t d = 0; d < Dests; d++)
            {
                if (Line.Args[d] == "discard")
                    continue;
                std::string Name, Mask;
                if (!ParseDestination(Line.Args[d], true, Name, Mask))
                    return false;
                std::string Expression = Results[d];
                if (Scale != 1.0)
                    Expression = "(" + Expression + ") * " + std::to_string(Scale);
                if (bSaturate)
                    Expression = Clamp01(Expression);
                Body += "  ";
                WriteAssignment(Body, Name, Mask, Expression);
            }
            Body += "    }\n";
            continue;
        }
        if (Op == "xfc")
        {
            if (Line.Args.size() != 7)
                return false;
            std::string S[7];
            for (int i = 0; i < 7; i++)
            {
                S[i] = SourceExpression(Line.Args[i], true);
                if (S[i].empty())
                    return false;
                S[i] = Clamp01(S[i]);
            }
            Body += "    { float4 xfcProd = " + S[4] + " * " + S[5] + ";\n";
            Body += "      r0 = " + Clamp01("float4((" + S[0] + " * " + S[1] + " + (float4(1.0, 1.0, 1.0, 1.0) - " + S[0] + ") * " + S[2] + " + " + S[3] + ").xyz, (" + S[6] + ").w)") + "; }\n";
            continue;
        }

        std::string Name, Mask;
        if (!ParseDestination(Line.Args[0], true, Name, Mask))
            return false;
        std::vector<std::string> Sources;
        for (size_t i = 1; i < Line.Args.size(); i++)
        {
            Sources.push_back(SourceExpression(Line.Args[i], true));
            if (Sources.back().empty())
                return false;
        }
        std::string Expression = InstructionExpression(Op, Sources, true);
        if (Expression.empty())
            return false;
        if (Scale != 1.0)
            Expression = "(" + Expression + ") * " + std::to_string(Scale);
        if (bSaturate)
            Expression = Clamp01(Expression);
        WriteAssignment(Body, Name, Mask, Expression);
    }
    return bHeader;
}

std::string Registers(const std::string& Body, bool bAlwaysR0)
{
    std::string Text;
    for (int i = 0; i < 12; i++)
    {
        const std::string Reg = "r" + std::to_string(i);
        if ((bAlwaysR0 && i == 0) || UsesIdent(Body, Reg))
            Text += "    float4 " + Reg + " = float4(0.0, 0.0, 0.0, 0.0);\n";
    }
    return Text;
}

}

bool TranslateHardwareShaderCg(const std::string& VertexText, const std::string& PixelText, const std::string& Macros, unsigned CubeStages,
    unsigned ColorInputs, bool bAlphaTest, unsigned SignedStages, std::string& OutVertex, std::string& OutFragment, unsigned& OutInputs)
{
    GInputs = 0;
    std::string VertexBody, PixelBody;
    if (!TranslateVertex(ExpandMacros(VertexText, Macros), VertexBody) || !TranslatePixel(PixelText, CubeStages, SignedStages, PixelBody))
        return false;
    OutInputs = GInputs;

    std::string VertexScale;
    for (int Stage = 0; Stage < 4; Stage++)
    {
        if (CubeStages & (1u << Stage))
            continue;
        const std::string N = std::to_string(Stage);
        const std::string Var = "vt" + N;
        const std::string Plain = "tex2D(s" + N + ", (" + Var + ".xy) * u_ts[" + N + "].xy)";
        const std::string BumpHead = "tex2D(s" + N + ", (" + Var + ".xy + ";
        const std::string BumpTail = ") * u_ts[" + N + "].xy)";
        size_t Uses = 0, Reads = 0;
        for (size_t At = PixelBody.find(Var); At != std::string::npos; At = PixelBody.find(Var, At + 1))
            Uses++;
        for (size_t At = PixelBody.find(Plain); At != std::string::npos; At = PixelBody.find(Plain, At + 1))
            Reads++;
        for (size_t At = PixelBody.find(BumpHead); At != std::string::npos; At = PixelBody.find(BumpHead, At + 1))
            Reads++;
        if (!Uses || Uses != Reads)
            continue;
        std::string Body;
        for (size_t At = 0;;)
        {
            const size_t P = PixelBody.find(Plain, At), B = PixelBody.find(BumpHead, At);
            const size_t Next = std::min(P, B);
            if (Next == std::string::npos)
            {
                Body += PixelBody.substr(At);
                break;
            }
            Body += PixelBody.substr(At, Next - At);
            if (Next == P)
            {
                Body += "tex2D(s" + N + ", " + Var + ".xy)";
                At = P + Plain.size();
            }
            else
            {
                const size_t Tail = PixelBody.find(BumpTail, B);
                if (Tail == std::string::npos)
                    return false;
                const std::string Offset = PixelBody.substr(B + BumpHead.size(), Tail - B - BumpHead.size());
                Body += "tex2D(s" + N + ", " + Var + ".xy + (" + Offset + ") * u_ts[" + N + "].xy)";
                At = Tail + BumpTail.size();
            }
        }
        PixelBody = Body;
        VertexScale += "    " + Var + ".xy *= u_vts[" + N + "].xy;\n";
    }

    // Vertex shader (native SceGxm Cg)
    OutVertex = "void main(\n";
    for (int i = 0; i < 16; i++)
    {
        if (GInputs & (1u << i))
            OutVertex += "    float4 a_i" + std::to_string(i) + ",\n";
    }
    OutVertex += "    uniform float4 c[96],\n";
    OutVertex += "    uniform float4 u_half,\n";
    if (!VertexScale.empty())
        OutVertex += "    uniform float4 u_vts[4],\n";
    OutVertex += R"(    out float4 vd0 : TEXCOORD0,
    out float4 vd1 : TEXCOORD1,
    out float4 vt0 : TEXCOORD2,
    out float4 vt1 : TEXCOORD3,
    out float4 vt2 : TEXCOORD4,
    out float4 vt3 : TEXCOORD5,
    out float4 outPos : POSITION)
{
)";
    for (int i = 0; i < 16; i++)
    {
        if (!(GInputs & (1u << i)))
            continue;
        const std::string N = std::to_string(i);
        OutVertex += (ColorInputs & (1u << i)) ? "    float4 a_v" + N + " = u_half.w > 0.5 ? a_i" + N + ".zyxw : a_i" + N + ";\n"
                                               : "    float4 a_v" + N + " = a_i" + N + ";\n";
    }
    OutVertex += Registers(VertexBody, false);
    OutVertex += R"(    float4 oPos = float4(0.0, 0.0, 0.0, 0.0);
    float4 unusedFog = float4(0.0, 0.0, 0.0, 0.0);
    float4 unusedPts = float4(0.0, 0.0, 0.0, 0.0);
    vd0 = float4(0.0, 0.0, 0.0, 0.0); vd1 = float4(0.0, 0.0, 0.0, 0.0);
    vt0 = float4(0.0, 0.0, 0.0, 0.0); vt1 = float4(0.0, 0.0, 0.0, 0.0);
    vt2 = float4(0.0, 0.0, 0.0, 0.0); vt3 = float4(0.0, 0.0, 0.0, 0.0);
)";
    OutVertex += VertexBody;
    OutVertex += VertexScale;
    // SceGxm hardware frustum clipping uses [-w, +w] (mapped to [0, 1] by viewport zOffset=0.5, zScale=0.5).
    // Half-pixel offset and optional Y flip (u_half.z = 1 for screen, -1 for RT if needed).
    OutVertex += R"(    oPos.x += u_half.x * oPos.w;
    oPos.y -= u_half.y * oPos.w;
    outPos = float4(oPos.x, oPos.y * u_half.z, 2.0 * oPos.z - oPos.w, oPos.w);
}
)";

    // Fragment shader (native SceGxm Cg)
    OutFragment = R"(float4 main(
    float4 vd0 : TEXCOORD0,
    float4 vd1 : TEXCOORD1,
    float4 vt0 : TEXCOORD2,
    float4 vt1 : TEXCOORD3,
    float4 vt2 : TEXCOORD4,
    float4 vt3 : TEXCOORD5,
    uniform float4 u_c[8],
    uniform float4 u_ts[4],
    uniform float4 u_bump,
    uniform float u_aref,
)";
    for (int Stage = 0; Stage < 4; Stage++)
    {
        const std::string N = std::to_string(Stage);
        OutFragment += std::string("    uniform ") + (CubeStages & (1u << Stage) ? "samplerCUBE" : "sampler2D") +
            " s" + N + " : TEXUNIT" + N + (Stage < 3 ? ",\n" : "\n");
    }
    OutFragment += ") : COLOR\n{\n";
    for (int i = 0; i < 8; i++)
    {
        const std::string Reg = "C" + std::to_string(i);
        if (UsesIdent(PixelBody, Reg))
            OutFragment += "    float4 " + Reg + " = u_c[" + std::to_string(i) + "];\n";
    }
    for (int i = 0; i < 4; i++)
    {
        const std::string Reg = "t" + std::to_string(i);
        if (UsesIdent(PixelBody, Reg))
            OutFragment += "    float4 " + Reg + " = float4(0.0, 0.0, 0.0, 0.0);\n";
    }
    for (int i = 0; i < 3; i++)
    {
        const std::string Reg = "m" + std::to_string(i);
        if (UsesIdent(PixelBody, Reg))
            OutFragment += "    float " + Reg + " = 0.0;\n";
    }
    OutFragment += Registers(PixelBody, true);
    OutFragment += PixelBody;
    if (bAlphaTest)
        OutFragment += "    if (r0.w < u_aref)\n        discard;\n";
    OutFragment += "    return r0;\n}\n";
    return true;
}

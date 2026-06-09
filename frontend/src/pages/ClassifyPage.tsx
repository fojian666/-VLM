import { useState, useRef, useCallback, useEffect, useMemo } from "react";
import {
  Upload,
  AlertCircle,
  CheckCircle2,
  XCircle,
  Loader2,
  FileImage,
  ArrowRight,
  Cpu,
  Cloud,
  AlertTriangle,
  ShieldCheck,
  MoveHorizontal,
} from "lucide-react";
import { classifyImagePair } from "../api";
import type { ClassificationResult } from "../types";

/* ─────────── 子组件 ─────────── */

/** 1. 打字机效果 */
function TypewriterText({ text, speed = 12 }: { text: string; speed?: number }) {
  const [display, setDisplay] = useState("");
  const [done, setDone] = useState(false);
  useEffect(() => {
    setDisplay("");
    setDone(false);
    let i = 0;
    const timer = setInterval(() => {
      i++;
      setDisplay(text.slice(0, i));
      if (i >= text.length) {
        clearInterval(timer);
        setDone(true);
      }
    }, speed);
    return () => clearInterval(timer);
  }, [text, speed]);
  return (
    <span>
      {display}
      {!done && <span className="animate-pulse">|</span>}
    </span>
  );
}

/** 3. 图片对比滑块 */
function ImageCompareSlider({ before, after }: { before: string; after: string }) {
  const [slider, setSlider] = useState(50);
  const containerRef = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  const move = useCallback(
    (clientX: number) => {
      const rect = containerRef.current?.getBoundingClientRect();
      if (!rect) return;
      const x = Math.max(0, Math.min(clientX - rect.left, rect.width));
      setSlider((x / rect.width) * 100);
    },
    []
  );

  useEffect(() => {
    const up = () => (dragging.current = false);
    window.addEventListener("mouseup", up);
    window.addEventListener("touchend", up);
    return () => {
      window.removeEventListener("mouseup", up);
      window.removeEventListener("touchend", up);
    };
  }, []);

  return (
    <div
      ref={containerRef}
      className="relative w-full h-64 md:h-80 rounded-xl overflow-hidden cursor-ew-resize select-none border"
      style={{ borderColor: "var(--border)" }}
      onMouseMove={(e) => dragging.current && move(e.clientX)}
      onTouchMove={(e) => dragging.current && move(e.touches[0].clientX)}
    >
      {/* after (底层) */}
      <img src={after} alt="after" className="absolute inset-0 w-full h-full object-contain bg-black/20" />
      {/* before (裁剪层) */}
      <div
        className="absolute inset-0 overflow-hidden"
        style={{ clipPath: `inset(0 ${100 - slider}% 0 0)` }}
      >
        <img src={before} alt="before" className="absolute inset-0 w-full h-full object-contain bg-black/20" />
      </div>
      {/* 滑块线 */}
      <div
        className="absolute top-0 bottom-0 w-0.5"
        style={{ left: `${slider}%`, background: "var(--accent)" }}
      >
        <div
          className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-8 h-8 rounded-full flex items-center justify-center shadow-lg"
          style={{ background: "var(--accent)", cursor: "ew-resize" }}
          onMouseDown={() => (dragging.current = true)}
          onTouchStart={() => (dragging.current = true)}
        >
          <MoveHorizontal className="w-4 h-4" style={{ color: "#0f172a" }} />
        </div>
      </div>
      {/* 标签 */}
      <span className="absolute top-2 left-2 px-2 py-0.5 rounded text-[10px] font-medium bg-black/50 text-white">前时相</span>
      <span className="absolute top-2 right-2 px-2 py-0.5 rounded text-[10px] font-medium bg-black/50 text-white">后时相</span>
    </div>
  );
}

/** 4. 置信度环形图 */
function ConfidenceRing({ confidence, accent }: { confidence: string; accent: string }) {
  const pct = useMemo(() => {
    if (confidence === "高") return 85;
    if (confidence === "中") return 55;
    if (confidence === "低") return 25;
    return 50;
  }, [confidence]);

  const r = 18;
  const c = 2 * Math.PI * r;
  const dash = (pct / 100) * c;

  return (
    <div className="flex items-center gap-2">
      <svg width="44" height="44" viewBox="0 0 44 44">
        <circle cx="22" cy="22" r={r} fill="none" stroke="rgba(148,163,184,0.15)" strokeWidth="3" />
        <circle
          cx="22"
          cy="22"
          r={r}
          fill="none"
          stroke={accent}
          strokeWidth="3"
          strokeLinecap="round"
          strokeDasharray={`${dash} ${c - dash}`}
          transform="rotate(-90 22 22)"
          style={{ transition: "stroke-dasharray 0.8s ease" }}
        />
      </svg>
      <div>
        <div className="text-xs font-medium" style={{ color: accent }}>{confidence || "未知"}</div>
        <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>置信度</div>
      </div>
    </div>
  );
}

/** 5. Stagger 包装 */
function StaggerContainer({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <div className={`stagger-children ${className}`}>{children}</div>;
}

/* ─────────── 主页面 ─────────── */

export default function ClassifyPage() {
  const [beforeFile, setBeforeFile] = useState<File | null>(null);
  const [afterFile, setAfterFile] = useState<File | null>(null);
  const [beforePreview, setBeforePreview] = useState<string | null>(null);
  const [afterPreview, setAfterPreview] = useState<string | null>(null);
  const [localResult, setLocalResult] = useState<ClassificationResult | null>(null);
  const [apiResult, setApiResult] = useState<ClassificationResult | null>(null);
  const [localRaw, setLocalRaw] = useState<string>("");
  const [apiRaw, setApiRaw] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragTarget, setDragTarget] = useState<"before" | "after" | null>(null);
  const [ripple, setRipple] = useState<{ x: number; y: number; id: number } | null>(null);

  const beforeInputRef = useRef<HTMLInputElement>(null);
  const afterInputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(
    (file: File, target: "before" | "after") => {
      if (!file.type.startsWith("image/")) {
        setError("请上传图片文件（jpg/png/webp 等）");
        return;
      }
      setError(null);
      if (target === "before") {
        setBeforeFile(file);
        setBeforePreview(URL.createObjectURL(file));
      } else {
        setAfterFile(file);
        setAfterPreview(URL.createObjectURL(file));
      }
      setLocalResult(null);
      setApiResult(null);
      setLocalRaw("");
      setApiRaw("");
    },
    []
  );

  const onDrop = useCallback(
    (e: React.DragEvent, target: "before" | "after") => {
      e.preventDefault();
      setDragTarget(null);
      const file = e.dataTransfer.files?.[0];
      if (file) handleFile(file, target);
    },
    [handleFile]
  );

  const onChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>, target: "before" | "after") => {
      const file = e.target.files?.[0];
      if (file) handleFile(file, target);
    },
    [handleFile]
  );

  const handleSubmit = useCallback(async () => {
    if (!beforeFile || !afterFile) {
      setError("请上传前时相和后时相两张图片");
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const res = await classifyImagePair(beforeFile, afterFile);
      setLocalResult(res.local.classification);
      setApiResult(res.api.classification);
      setLocalRaw(res.local.raw_output);
      setApiRaw(res.api.raw_output);
    } catch (err) {
      setError(err instanceof Error ? err.message : "分类请求失败");
    } finally {
      setLoading(false);
    }
  }, [beforeFile, afterFile]);

  /* 1. 一致性判断 */
  const consensus = useMemo(() => {
    if (!localResult || !apiResult) return null;
    const localValid = localResult.is_valid_clue === true;
    const apiValid = apiResult.is_valid_clue === true;
    return localValid === apiValid ? "agree" : "disagree";
  }, [localResult, apiResult]);

  const UploadBox = ({
    label,
    target,
    preview,
  }: {
    label: string;
    target: "before" | "after";
    preview: string | null;
  }) => {
    const isActive = dragTarget === target;
    return (
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragTarget(target);
        }}
        onDragLeave={() => setDragTarget(null)}
        onDrop={(e) => onDrop(e, target)}
        onClick={() =>
          target === "before"
            ? beforeInputRef.current?.click()
            : afterInputRef.current?.click()
        }
        className={`relative border-2 border-dashed rounded-xl p-6 text-center cursor-pointer transition-all flex flex-col items-center justify-center min-h-[200px] overflow-hidden ${
          isActive
            ? "border-[var(--accent)] bg-[rgba(56,189,248,0.05)] scale-[1.02]"
            : "border-[var(--border)] hover:border-[var(--accent)] hover:bg-[rgba(56,189,248,0.03)]"
        }`}
      >
        {/* 6. 磁吸波纹 */}
        {isActive && (
          <span className="pointer-events-none absolute inset-0 rounded-xl border-2 border-[var(--accent)] animate-ping opacity-20" />
        )}
        <input
          ref={target === "before" ? beforeInputRef : afterInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => onChange(e, target)}
        />
        {preview ? (
          <img
            src={preview}
            alt={label}
            className="w-full h-full max-h-[180px] object-contain rounded-lg"
          />
        ) : (
          <div className="flex flex-col items-center gap-2">
            <div
              className="w-10 h-10 rounded-lg flex items-center justify-center transition-transform hover:scale-110"
              style={{ background: "rgba(56,189,248,0.1)" }}
            >
              <Upload className="w-5 h-5" style={{ color: "var(--accent)" }} />
            </div>
            <div>
              <p className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                {label}
              </p>
              <p className="text-xs mt-0.5" style={{ color: "var(--text-muted)" }}>
                点击或拖拽上传
              </p>
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="space-y-1">
        <h2 className="text-lg font-medium" style={{ color: "var(--text-primary)" }}>
          耕地变化检测 — 双时相对比分类
        </h2>
        <p className="text-sm" style={{ color: "var(--text-muted)" }}>
          上传同一位置前后两个时相的无人机照片（间隔约1.5个月），模型将自动判断是否发生非农化/非粮化变化
        </p>
      </div>

      {/* Upload area */}
      <div className="grid grid-cols-1 md:grid-cols-[1fr_auto_1fr] gap-4 items-center">
        <UploadBox label="前时相图片" target="before" preview={beforePreview} />
        <div className="flex items-center justify-center">
          <ArrowRight className="w-6 h-6 hidden md:block" style={{ color: "var(--text-muted)" }} />
          <span className="md:hidden text-xs" style={{ color: "var(--text-muted)" }}>↓</span>
        </div>
        <UploadBox label="后时相图片" target="after" preview={afterPreview} />
      </div>

      {/* Submit button — 10. 流光 loading */}
      <button
        onClick={handleSubmit}
        disabled={loading || !beforeFile || !afterFile}
        className={`w-full py-3 rounded-xl text-sm font-medium transition-all disabled:opacity-40 disabled:cursor-not-allowed relative overflow-hidden ${
          loading ? "shimmer-btn" : ""
        }`}
        style={{
          background: beforeFile && afterFile && !loading ? "var(--accent)" : "rgba(56,189,248,0.2)",
          color: beforeFile && afterFile ? "#0f172a" : "var(--text-muted)",
        }}
      >
        {loading ? (
          <span className="flex items-center justify-center gap-2 relative z-10">
            <Loader2 className="w-4 h-4 animate-spin" />
            模型推理中，请稍候...
          </span>
        ) : (
          "开始对比分析"
        )}
      </button>

      {/* Error */}
      {error && (
        <div
          className="flex items-center gap-2 px-4 py-3 rounded-lg text-sm"
          style={{ background: "rgba(248,113,113,0.1)", color: "#f87171" }}
        >
          <AlertCircle className="w-4 h-4 shrink-0" />
          {error}
        </div>
      )}

      {/* Result */}
      {(localResult || apiResult) && !loading && (
        <StaggerContainer className="space-y-4">
          {/* 1. 一致性指示 */}
          {consensus && (
            <div
              className={`flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-medium animate-fade-in-up ${
                consensus === "agree" ? "consensus-pulse" : "disagree-shake"
              }`}
              style={{
                background:
                  consensus === "agree"
                    ? "rgba(52,211,153,0.1)"
                    : "rgba(245,158,11,0.1)",
                color: consensus === "agree" ? "#34d399" : "#f59e0b",
                border: `1px solid ${consensus === "agree" ? "rgba(52,211,153,0.3)" : "rgba(245,158,11,0.3)"}`,
              }}
            >
              {consensus === "agree" ? (
                <ShieldCheck className="w-4 h-4 shrink-0" />
              ) : (
                <AlertTriangle className="w-4 h-4 shrink-0" />
              )}
              {consensus === "agree"
                ? "两模型达成共识"
                : "两模型存在分歧，建议人工复核"}
            </div>
          )}

          {/* 3. 图片对比滑块 */}
          {beforePreview && afterPreview && (
            <div className="animate-fade-in-up" style={{ animationDelay: "0.05s" }}>
              <ImageCompareSlider before={beforePreview} after={afterPreview} />
            </div>
          )}

          {/* Dual model results — 5. stagger */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="animate-fade-in-up" style={{ animationDelay: "0.1s" }}>
              <ResultCard
                title="本地基座模型"
                icon={<Cpu className="w-4 h-4" />}
                accent="#10b981"
                result={localResult}
                rawOutput={localRaw}
              />
            </div>
            <div className="animate-fade-in-up" style={{ animationDelay: "0.25s" }}>
              <ResultCard
                title="Qwen-VL-Max"
                icon={<Cloud className="w-4 h-4" />}
                accent="#0ea5e9"
                result={apiResult}
                rawOutput={apiRaw}
              />
            </div>
          </div>
        </StaggerContainer>
      )}
    </div>
  );
}

/* ─────────── ResultCard ─────────── */

function ResultCard({
  title,
  icon,
  accent,
  result,
  rawOutput,
}: {
  title: string;
  icon: React.ReactNode;
  accent: string;
  result: ClassificationResult | null;
  rawOutput: string;
}) {
  if (!result) {
    return (
      <div
        className="rounded-xl border p-5 flex items-center justify-center min-h-[200px]"
        style={{ borderColor: "var(--border)", background: "rgba(15,23,42,0.5)" }}
      >
        <span className="text-sm" style={{ color: "var(--text-muted)" }}>
          无结果
        </span>
      </div>
    );
  }

  const isValid = result.is_valid_clue === true;
  const isInvalid = result.is_valid_clue === false;

  return (
    <div
      className="rounded-xl border p-5 space-y-4"
      style={{
        borderColor: isValid
          ? `${accent}4D`
          : isInvalid
          ? "rgba(52,211,153,0.3)"
          : "var(--border)",
        background: isValid
          ? `${accent}0D`
          : isInvalid
          ? "rgba(52,211,153,0.05)"
          : "rgba(15,23,42,0.5)",
      }}
    >
      {/* Header */}
      <div
        className="flex items-center gap-2 pb-3 border-b"
        style={{ borderColor: "var(--border)" }}
      >
        <span style={{ color: accent }}>{icon}</span>
        <span className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
          {title}
        </span>
      </div>

      {/* Verdict + 4. 置信度环 */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          {isValid ? (
            <XCircle className="w-6 h-6 shrink-0" style={{ color: "#f87171" }} />
          ) : (
            <CheckCircle2 className="w-6 h-6 shrink-0" style={{ color: "#34d399" }} />
          )}
          <div>
            <p className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
              {isValid ? "检测到变化 — 存在有效线索" : "未检测到变化 — 无异常"}
            </p>
          </div>
        </div>
        <ConfidenceRing confidence={result.confidence || "未知"} accent={accent} />
      </div>

      {/* Category */}
      <div className="space-y-2">
        <div className="flex items-center gap-2 text-xs" style={{ color: "var(--text-muted)" }}>
          <FileImage className="w-3.5 h-3.5" />
          类别
        </div>
        <span
          className="inline-block px-2.5 py-1 rounded-md text-xs font-medium"
          style={{
            background: isValid ? `${accent}26` : "rgba(52,211,153,0.15)",
            color: isValid ? accent : "#34d399",
          }}
        >
          {result.category || "未知"}
        </span>
      </div>

      {/* Evidence */}
      {result.evidence && result.evidence.length > 0 && (
        <div className="space-y-2">
          <div className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
            证据
          </div>
          <ul className="space-y-1.5">
            {result.evidence.map((e, i) => (
              <li
                key={i}
                className="flex items-start gap-2 text-sm"
                style={{ color: "var(--text-secondary)" }}
              >
                <span
                  className="mt-1.5 w-1 h-1 rounded-full shrink-0"
                  style={{ background: accent }}
                />
                {e}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* 2. Reasoning — 打字机 */}
      {result.reasoning && (
        <div className="space-y-2">
          <div className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
            推理过程
          </div>
          <p className="text-sm leading-relaxed" style={{ color: "var(--text-secondary)" }}>
            <TypewriterText text={result.reasoning} speed={10} />
          </p>
        </div>
      )}

      {/* Raw output */}
      <details className="rounded-lg border overflow-hidden" style={{ borderColor: "var(--border)" }}>
        <summary
          className="px-4 py-3 text-xs cursor-pointer select-none"
          style={{ color: "var(--text-muted)", background: "rgba(15,23,42,0.5)" }}
        >
          查看原始输出
        </summary>
        <pre
          className="px-4 py-3 text-xs overflow-auto max-h-48"
          style={{ color: "var(--text-secondary)", background: "rgba(0,0,0,0.2)" }}
        >
          {rawOutput}
        </pre>
      </details>
    </div>
  );
}

import { NavLink, Outlet, useLocation } from "react-router-dom";
import { Database, Search, Orbit, GitCompare, ScanSearch } from "lucide-react";
import ParticleBackground from "./ParticleBackground";
import MouseGlow from "./MouseGlow";

const navItems = [
  { to: "/vectors", icon: Database, label: "向量库", color: "#0ea5e9", bg: "rgba(14,165,233,0.08)" },
  { to: "/search", icon: Search, label: "相似度检索", color: "#8b5cf6", bg: "rgba(139,92,246,0.08)" },
  { to: "/compare", icon: GitCompare, label: "配对对比", color: "#f59e0b", bg: "rgba(245,158,11,0.08)" },
  { to: "/classify", icon: ScanSearch, label: "智能分类", color: "#10b981", bg: "rgba(16,185,129,0.08)" },
];

export default function Layout() {
  const location = useLocation();
  const activeItem = navItems.find((i) => location.pathname === i.to);

  return (
    <div
      className="relative flex h-screen w-screen overflow-hidden transition-all duration-700 ease-in-out"
      style={{
        background: activeItem
          ? `radial-gradient(ellipse 80% 60% at 50% 0%, ${activeItem.color}22 0%, ${activeItem.color}08 35%, #070b14 70%), radial-gradient(ellipse 60% 50% at 80% 100%, ${activeItem.color}10 0%, transparent 60%)`
          : "var(--bg-primary)",
      }}
    >
      <ParticleBackground />
      <MouseGlow />
      {/* Sidebar */}
      <aside className="hidden md:flex flex-col w-60 shrink-0 border-r relative z-10" style={{ borderColor: "var(--border)", background: "rgba(15,23,42,0.8)" }}>
        <div className="flex items-center gap-3 px-6 h-16">
          <div className="relative">
            <Orbit className="w-6 h-6" style={{ color: "var(--accent)" }} />
            <div className="absolute inset-0 blur-lg opacity-50" style={{ background: "var(--accent)" }} />
          </div>
          <div>
            <span className="font-semibold text-sm tracking-wide block">Image RAG</span>
            <span className="text-[10px]" style={{ color: "var(--text-muted)" }}>知识库控制台</span>
          </div>
        </div>

        <nav className="flex-1 py-4 px-3 space-y-1">
          {navItems.map((item) => {
            const isActive = location.pathname === item.to;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition-all duration-300 ease-out nav-icon-hover ${
                  isActive ? "font-medium" : "hover:bg-white/[0.03]"
                }`}
                style={{
                  background: isActive ? item.bg : undefined,
                  color: isActive ? item.color : "var(--text-secondary)",
                }}
              >
                <div className="relative">
                  <item.icon className="w-4 h-4" />
                  {isActive && (
                    <div className="absolute inset-0 blur-md opacity-60" style={{ background: item.color }} />
                  )}
                </div>
                {item.label}
                {isActive && (
                  <div className="ml-auto w-1 h-4 rounded-full transition-all duration-300" style={{ background: item.color }} />
                )}
              </NavLink>
            );
          })}
        </nav>

        <div className="px-4 py-4 border-t" style={{ borderColor: "var(--border)" }}>
          <div className="flex items-center gap-2 px-3 py-2 rounded-lg" style={{ background: "rgba(52,211,153,0.05)" }}>
            <span className="heartbeat-dot inline-flex rounded-full h-2 w-2" style={{ background: "var(--t2)" }} />
            <span className="text-xs" style={{ color: "var(--text-muted)" }}>服务正常运行</span>
          </div>
        </div>
      </aside>

      {/* Mobile bottom nav */}
      <nav className="md:hidden fixed bottom-0 left-0 right-0 z-50 flex justify-around border-t h-16 items-center glass">
        {navItems.map((item) => {
          const isActive = location.pathname === item.to;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              className="flex flex-col items-center gap-1 text-xs py-1 px-4 rounded-lg transition-all duration-300 nav-icon-hover"
              style={{
                color: isActive ? item.color : "var(--text-muted)",
                background: isActive ? item.bg : undefined,
              }}
            >
              <item.icon className="w-5 h-5" />
              {item.label}
            </NavLink>
          );
        })}
      </nav>

      {/* Main content */}
      <main className="flex-1 flex flex-col min-w-0 overflow-hidden relative z-10">
        <header className="flex items-center justify-between h-16 px-6 border-b shrink-0 glass">
          <div className="flex items-center gap-2">
            {activeItem && (
              <div
                className="w-1.5 h-5 rounded-full transition-all duration-300"
                style={{ background: activeItem.color }}
              />
            )}
            <h1 className="text-sm font-medium transition-colors duration-300" style={{ color: activeItem ? activeItem.color : "var(--text-primary)" }}>
              {location.pathname === "/vectors"
                ? "向量库浏览"
                : location.pathname === "/compare"
                ? "图像配对对比"
                : location.pathname === "/classify"
                ? "耕地智能分类"
                : "语义相似度检索"}
            </h1>
          </div>
          <div className="flex items-center gap-3">
            <span className="px-2 py-1 rounded-md text-[10px] font-mono border" style={{ borderColor: "var(--border)", color: "var(--text-muted)" }}>
              v0.1.0
            </span>
          </div>
        </header>
        <div className="flex-1 overflow-auto p-6 pb-20 md:pb-6">
          <Outlet />
        </div>
      </main>
    </div>
  );
}

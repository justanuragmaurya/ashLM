/** Small line icons (24×24 grid, drawn with the current text color). */
type P = { size?: number };
const svg = (size: number, children: React.ReactNode) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8}
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{children}</svg>
);
export const PlusIcon = ({ size = 18 }: P) => svg(size, <path d="M12 5v14M5 12h14" />);
export const SearchIcon = ({ size = 18 }: P) => svg(size, <><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" /></>);
export const SidebarIcon = ({ size = 18 }: P) => svg(size, <><rect x="3" y="4" width="18" height="16" rx="3" /><path d="M9 4v16" /></>);
export const ArrowUpIcon = ({ size = 18 }: P) => svg(size, <path d="M12 19V5M6 11l6-6 6 6" />);
export const StopIcon = ({ size = 14 }: P) => (
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2.5" fill="currentColor" /></svg>
);
export const TrashIcon = ({ size = 15 }: P) => svg(size, <path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3" />);
export const CopyIcon = ({ size = 15 }: P) => svg(size, <><rect x="9" y="9" width="11" height="11" rx="2" /><path d="M5 15V5a2 2 0 0 1 2-2h8" /></>);
export const RetryIcon = ({ size = 15 }: P) => svg(size, <path d="M4 12a8 8 0 1 0 2.3-5.6M4 4v5h5" />);
export const ChipIcon = ({ size = 15 }: P) => svg(size, <><rect x="6" y="6" width="12" height="12" rx="2" /><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" /></>);
export const CalcIcon = ({ size = 14 }: P) => svg(size, <><rect x="5" y="3" width="14" height="18" rx="2" /><path d="M8 7h8M8 12h2M14 12h2M8 16h2M14 16h2" /></>);
export const Logo = ({ size = 22 }: P) => (
  <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
    <rect width="32" height="32" rx="8" fill="var(--accent)" />
    <path d="M10 22l6-13 6 13M12.5 17h7" stroke="#0b1020" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" fill="none" />
  </svg>
);

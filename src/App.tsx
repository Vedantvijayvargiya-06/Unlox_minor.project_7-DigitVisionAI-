import { useEffect, useState } from 'react';
import { Menu, X } from 'lucide-react';
import type { MetricsResponse, PageId, PendingSample } from './types';
import { fetchMetrics } from './lib/api';
import { HomePage } from './pages/HomePage';
import { RecognizePage } from './pages/RecognizePage';
import { DrawPage } from './pages/DrawPage';
import { PerformancePage } from './pages/PerformancePage';
import { HowItWorksPage } from './pages/HowItWorksPage';
import { AboutPage } from './pages/AboutPage';

const PRIMARY_NAV: { id: PageId; label: string }[] = [
  { id: 'home', label: 'Home' },
  { id: 'recognize', label: 'Recognize' },
  { id: 'draw', label: 'Draw' },
  { id: 'performance', label: 'Performance' },
  { id: 'how-it-works', label: 'How It Works' },
];

export default function App() {
  const [page, setPage] = useState<PageId>('home');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [pendingSample, setPendingSample] = useState<PendingSample | null>(null);

  useEffect(() => {
    fetchMetrics()
      .then(setMetrics)
      .catch(() => setMetrics(null));
  }, []);

  const navigate = (next: PageId) => {
    setPage(next);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => navigate('home')}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
            style={{ fontFamily: 'var(--font-display)' }}
          >
            DigitVision AI
          </button>

          <nav
            className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600"
            aria-label="Primary navigation"
          >
            {PRIMARY_NAV.map((item) => {
              const active = page === item.id;
              return (
                <button
                  type="button"
                  key={item.id}
                  onClick={() => navigate(item.id)}
                  className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'border-indigo-700 text-slate-900 font-semibold'
                      : 'border-transparent hover:text-slate-900 hover:border-slate-300'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => navigate('recognize')}
              className="hidden sm:inline-flex items-center justify-center px-4 py-2 text-xs font-semibold text-white bg-indigo-700 rounded-lg hover:bg-indigo-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Try Model
            </button>
            <button
              type="button"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
              className="md:hidden p-2 rounded-lg text-slate-700 hover:bg-slate-100 cursor-pointer"
              aria-label={mobileMenuOpen ? 'Close menu' : 'Open menu'}
              aria-expanded={mobileMenuOpen}
            >
              {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>

        {mobileMenuOpen && (
          <nav
            className="md:hidden border-t border-slate-200 bg-white px-4 py-3 space-y-1"
            aria-label="Mobile navigation"
          >
            {[...PRIMARY_NAV, { id: 'about' as PageId, label: 'About' }].map((item) => (
              <button
                type="button"
                key={item.id}
                onClick={() => navigate(item.id)}
                className={`block w-full text-left px-3 py-2.5 rounded-lg text-sm font-medium cursor-pointer ${
                  page === item.id
                    ? 'bg-indigo-50 text-indigo-800 font-semibold'
                    : 'text-slate-700 hover:bg-slate-50'
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>
        )}
      </header>

      <main className="flex-1 w-full max-w-6xl mx-auto px-4 sm:px-6 py-8 sm:py-12">
        {page === 'home' && (
          <HomePage
            metrics={metrics}
            onNavigate={navigate}
            onLoadSample={setPendingSample}
          />
        )}
        {page === 'recognize' && (
          <RecognizePage
            pendingSample={pendingSample}
            onClearPendingSample={() => setPendingSample(null)}
          />
        )}
        {page === 'draw' && <DrawPage />}
        {page === 'performance' && <PerformancePage />}
        {page === 'how-it-works' && <HowItWorksPage />}
        {page === 'about' && <AboutPage />}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <p>DigitVision AI · Built by Vedant Vijay · Minor Project 7</p>
          <div className="flex items-center gap-5">
            <button
              type="button"
              onClick={() => navigate('about')}
              className="hover:text-slate-900 transition-colors cursor-pointer"
            >
              About & Status
            </button>
            <a
              href="/VedantVijay_CNN_Streamlit_Report.pdf"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-slate-900 transition-colors"
            >
              Report PDF
            </a>
            <a
              href="https://github.com/Vedantvijayvargiya-06/Unlox_minor.project_7-DigitVisionAI-"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-slate-900 transition-colors"
            >
              GitHub
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}

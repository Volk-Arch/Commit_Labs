"""Эталон для А2 (отдача ядра): две частицы без пар (вакуум заполнен), мгновенный линейный потенциал 1+1:
  H = √(p² + m₁²) + √(p² + m₂²) + F|r|  (бесспиновое уравнение Солпитера, r — относительная координата, p — её импульс; полный импульс 0).
Сравнение: (а) одна частица массы m_e в поле неподвижного ядра √(p² + m_e²) + F|r|; (б) одна частица приведённой массы μ (нерелятивистская отдача).
Использование: python salpeter_ref.py m1 m2 F."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, numpy as np
def levels(F, ms, N=2048, Lb=120.0, k=3):
    x = (np.arange(N) - N // 2) * (Lb / N); p = 2 * np.pi * np.fft.fftfreq(N, Lb / N)
    T = sum(np.sqrt(p * p + m * m) for m in ms); Tm = np.fft.ifft(T[:, None] * np.fft.fft(np.eye(N), axis=0), axis=0).real
    return np.linalg.eigvalsh(0.5 * (Tm + Tm.T) + np.diag(F * np.abs(x)))[:k]
if __name__ == '__main__':
    m1, m2, F = map(float, sys.argv[1:4]); mu = m1 * m2 / (m1 + m2)
    e2 = levels(F, [m1, m2], N=1024, Lb=80.0); e1 = levels(F, [m2], N=1024, Lb=80.0); em = levels(F, [mu], N=1024, Lb=80.0)
    print('m₁ = %.4f, m₂ = %.4f, F = %.4f: пара (Солпитер) над m₁ + m₂: %s; одна m₂ у неподвижного ядра: %s; одна μ = %.4f: %s' % (
        m1, m2, F, np.round(e2 - m1 - m2, 4).tolist(), np.round(e1 - m2, 4).tolist(), mu, np.round(em - mu, 4).tolist()))

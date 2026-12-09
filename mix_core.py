"""Moteur « A + xG simplifiés » : moyenne des matrices de scores du modèle actuel (A) et du même modèle appris
sur des xG simplifiés (0,3 but par tir cadré environ, coefficient appris par championnat sur le passé).
Validé en rejouant le passé sur 5 championnats : meilleur que A sur le 1/N/2, le plus/moins de 2,5 buts,
les deux équipes marquent et le score exact. Il ne bat pas le marché (cote de clôture).
Le modèle mélangé se comporte comme l'ancien pour le reste de l'appli : tout ce qu'il ne redéfinit pas est
délégué au modèle actuel.
"""
import numpy as np
import pandas as pd

import shots_core as sh
import tune_core as tc
import xg_core as xc


class MixedModel:
    def __init__(self, base, shots_model):
        self._base = base
        self._s = shots_model
        self.mixed = shots_model is not None

    def __getattr__(self, name):
        if name in ("_base", "_s"):
            raise AttributeError(name)
        return getattr(self._base, name)

    def score_matrix(self, home, away, max_goals=8):
        MA = np.asarray(self._base.score_matrix(home, away, max_goals), dtype=float) \
            if max_goals != 8 else np.asarray(self._base.score_matrix(home, away), dtype=float)
        if self._s is None:
            return MA
        try:
            MS = np.asarray(self._s.score_matrix(home, away, max_goals=MA.shape[0] - 1), dtype=float)
        except Exception:                      # équipe inconnue du modèle xG : on garde le modèle actuel
            return MA
        M = (MA + MS) / 2
        return M / M.sum()


def build(code, base, cutoff, shots=None, n_seasons=4):
    """Renvoie un MixedModel. Sans colonnes de tirs ou en cas d'échec : modèle actuel seul (mixed = False)."""
    try:
        d = shots if shots is not None else sh.load_shots(code, n_seasons)
        cutoff = pd.Timestamp(cutoff)
        train = d[d["Date"] < cutoff]
        if len(train) < 200:
            return MixedModel(base, None)
        coef = sh.fit_proxy(train)
        train = sh.add_proxy(train, coef)
        s = xc.XGModel(*tc.DEFAULT).fit(train, ref_date=cutoff)
        return MixedModel(base, s)
    except Exception:
        return MixedModel(base, None)

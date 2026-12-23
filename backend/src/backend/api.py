from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.pipeline.score import current_teams, score_match, score_teams

app = FastAPI(title="Football prediction API")


class OddsRequest(BaseModel):
    """Decimal odds, as close to kick-off as possible."""

    home_odds: float = Field(gt=1, allow_inf_nan=False, examples=[1.80])
    draw_odds: float = Field(gt=1, allow_inf_nan=False, examples=[3.60])
    away_odds: float = Field(gt=1, allow_inf_nan=False, examples=[4.50])


class TeamsRequest(BaseModel):
    home_team: str = Field(examples=["Arsenal"])
    away_team: str = Field(examples=["Chelsea"])


class Prediction(BaseModel):
    prob_home: float
    prob_draw: float
    prob_away: float
    prediction: Literal["H", "D", "A"]


class TeamsPrediction(Prediction):
    home_exp_shots: float
    away_exp_shots: float
    data_until: date  # last match the form is based on


class Team(BaseModel):
    team: str
    league: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/teams")
def teams() -> list[Team]:
    """Teams that /predict/teams accepts."""
    return [Team(team=team, league=league) for team, league in current_teams().items()]


@app.post("/predict/odds")
def predict_odds(match: OddsRequest) -> Prediction:
    """Predict from closing odds. The most accurate model."""
    return Prediction(**score_match(match.home_odds, match.draw_odds, match.away_odds))


@app.post("/predict/teams")
def predict_teams(match: TeamsRequest) -> TeamsPrediction:
    """Predict from the teams' earlier matches, for when there are no odds yet."""
    try:
        return TeamsPrediction(**score_teams(match.home_team, match.away_team))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

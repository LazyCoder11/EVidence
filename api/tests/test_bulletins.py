import zipfile
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select

from ev_finder.bulletins import FileFormatError, load_bulletins, load_investigations
from ev_finder.db import make_session_factory
from ev_finder.models import Bulletin, BulletinVehicle, Investigation, InvestigationVehicle, SyncRun


def _zip(path: Path, rows: list[list[str]]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data.txt", "\r\n".join("\t".join(r) for r in rows) + "\r\n")
    return path


def _tsb(nid: str, make: str, model: str, year: str, comp: str = "ELECTRICAL SYSTEM",
         summary: str = "ICCU light \u00e2\u0080\u009cON\u00e2\u0080\u009d") -> list[str]:
    return [nid, "", "20260515", "26-EV-004H", "20260512", "Z14", "Service Campaign", make, model,
            year, comp, "BATTERY", "CONTROL", summary]


def _inv(num: str, make: str, model: str, year: str, camp: str = "", closed: str = "") -> list[str]:
    return [num, make, model, year, "ELECTRICAL SYSTEM", "Hyundai Motor America", "20230608", closed,
            camp, "Loss of Motive Power", "Owners report power loss."]


def test_bulletins_keep_only_our_cars_and_merge_repeated_rows(clean_db: Engine, tmp_path: Path) -> None:
    f = _zip(tmp_path / "a.zip", [
        _tsb("1", "HYUNDAI", "IONIQ 5", "2022"),
        _tsb("1", "HYUNDAI", "IONIQ 5", "2022", comp="POWER TRAIN"),
        _tsb("1", "HYUNDAI", "IONIQ 5", "2023"),
        _tsb("1", "HYUNDAI", "IONIQ 6", "2023"),
        _tsb("2", "HYUNDAI", "IONIQ 6", "2023"),
        _tsb("3", "CHEVROLET", "BOLT EUV", "9999"),
        _tsb("4", "TOYOTA", "BOLT", "2022"),
    ])
    g = _zip(tmp_path / "b.zip", [_tsb("5", "HYUNDAI", "IONIQ 5 N", "2025")])
    with make_session_factory(clean_db)() as s:
        for _ in range(2):  # loading twice changes nothing
            res = load_bulletins(s, [f, g])
        assert res.documents == 2 and res.skipped_unknown_year == 1
        b = s.get(Bulletin, "1")
        assert b.document_id == "26-EV-004H" and b.communication_type == "Service Campaign"
        assert b.components == ["ELECTRICAL SYSTEM", "POWER TRAIN"]
        assert b.summary == "ICCU light \u201cON\u201d"
        assert b.communication_date.isoformat() == "2026-05-12"
        links = s.execute(select(BulletinVehicle.nhtsa_id, BulletinVehicle.model, BulletinVehicle.model_year)
                          .order_by(BulletinVehicle.nhtsa_id, BulletinVehicle.model_year)).all()
        assert links == [("1", "IONIQ 5", 2022), ("1", "IONIQ 5", 2023), ("5", "IONIQ 5 N", 2025)]
        runs = dict(s.execute(select(SyncRun.model, func.max(SyncRun.record_count))
                              .where(SyncRun.source_type == "bulletin").group_by(SyncRun.model)).all())
        assert runs["IONIQ 5"] == 1 and runs["MODEL 3"] == 0


def test_missing_file_cannot_silently_shrink_a_car(clean_db: Engine, tmp_path: Path) -> None:
    f = _zip(tmp_path / "a.zip", [_tsb("1", "HYUNDAI", "IONIQ 5", "2022")])
    g = _zip(tmp_path / "b.zip", [_tsb("5", "TESLA", "MODEL 3", "2025")])
    with make_session_factory(clean_db)() as s:
        load_bulletins(s, [f, g])
        with pytest.raises(FileFormatError, match="IONIQ 5"):
            load_bulletins(s, [g])
        assert s.scalar(select(func.count()).select_from(Bulletin)) == 2


def test_changed_file_layout_is_refused(clean_db: Engine, tmp_path: Path) -> None:
    f = _zip(tmp_path / "a.zip", [_tsb("1", "HYUNDAI", "IONIQ 5", "2022") + ["extra"]])
    with make_session_factory(clean_db)() as s, pytest.raises(FileFormatError, match="columns"):
        load_bulletins(s, [f])


def test_investigations_link_to_recalls(clean_db: Engine, tmp_path: Path) -> None:
    f = _zip(tmp_path / "i.zip", [
        _inv("PE23011", "HYUNDAI", "IONIQ 5", "2022", "24V204000", "20240417"),
        _inv("PE23011", "HYUNDAI", "IONIQ 5", "2022", "24V868", "20240417"),
        _inv("PE26006", "TESLA", "MODEL 3", "2018"),
        _inv("PE1", "HYUNDAI", "IONIQ", "2022"),
    ])
    with make_session_factory(clean_db)() as s:
        assert load_investigations(s, f).documents == 2
        i = s.get(Investigation, "PE23011")
        assert i.campaign_numbers == ["24V204000", "24V868000"]
        assert i.closed_date.isoformat() == "2024-04-17"
        assert s.get(Investigation, "PE26006").closed_date is None
        assert s.scalar(select(func.count()).select_from(InvestigationVehicle)) == 2

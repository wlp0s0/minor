from datetime import datetime

THRESHOLDS = {
    "traffic_load": {"warning": 60, "critical": 80},
    "aqi": {"warning": 100, "critical": 150},
    "co2": {"warning": 200, "critical": 350},
    "pm25": {"warning": 35, "critical": 75},
    "speed_kmh": {"warning": 40, "critical": 20},  # inverted - low speed is bad
}

DISTRICT_NAMES = {
    "almaly": "Алмалинском",
    "bostandyk": "Бостандыкском",
    "medeu": "Медеуском",
    "zhetysu": "Жетысуском",
    "turksib": "Турксибском",
    "auezov": "Ауэзовском",
    "alatau": "Алатауском",
    "nauryzybai": "Наурызбайском",
}

TRAFFIC_RECOMMENDATIONS = {
    "critical": [
        "Перенаправить маршруты общественного транспорта через параллельные улицы",
        "Активировать светофорный режим «зелёная волна» на главных артериях",
        "Уведомить водителей через электронные табло о загруженности",
        "Направить сотрудников ДПС на ключевые перекрёстки района",
    ],
    "warning": [
        "Скорректировать циклы светофоров для улучшения пропускной способности",
        "Рекомендовать альтернативные маршруты через мобильные приложения",
        "Усилить мониторинг дорожной ситуации в районе",
    ]
}

ECOLOGY_RECOMMENDATIONS = {
    "critical": [
        "Уведомить население о высоком уровне загрязнения воздуха",
        "Ограничить въезд грузового транспорта в район",
        "Направить запрос в экологическую службу для проверки источников выбросов",
        "Рекомендовать использование масок и ограничение времени на улице",
    ],
    "warning": [
        "Усилить контроль за предприятиями с возможными выбросами",
        "Обновить данные на информационных табло города",
        "Провести профилактический мониторинг источников загрязнения",
    ]
}

def get_severity(value, metric):
    thresholds = THRESHOLDS.get(metric, {})
    if metric == "speed_kmh":
        if value < thresholds.get("critical", 20):
            return "critical"
        elif value < thresholds.get("warning", 40):
            return "warning"
        return "normal"
    else:
        if value > thresholds.get("critical", 9999):
            return "critical"
        elif value > thresholds.get("warning", 9999):
            return "warning"
        return "normal"

def analyze(current_data: dict, anomalies: dict, forecast: list) -> dict:
    """Generate AI analysis and recommendations for all districts"""
    
    critical_districts = []
    warning_districts = []
    all_issues = []

    for dist_id, data in current_data.items():
        dist_name = DISTRICT_NAMES.get(dist_id, dist_id)
        issues = []
        severity = "normal"

        traffic_sev = get_severity(data["traffic_load"], "traffic_load")
        aqi_sev = get_severity(data["aqi"], "aqi")
        speed_sev = get_severity(data["speed_kmh"], "speed_kmh")

        if traffic_sev == "critical" or speed_sev == "critical":
            severity = "critical"
            issues.append(f"Критическая загруженность дорог: {data['traffic_load']}% (норма <60%)")
        elif traffic_sev == "warning":
            severity = max(severity, "warning") if severity != "critical" else severity
            issues.append(f"Повышенный трафик: {data['traffic_load']}%")

        if aqi_sev == "critical":
            severity = "critical"
            issues.append(f"Опасный уровень AQI: {data['aqi']} (норма <100)")
        elif aqi_sev == "warning":
            issues.append(f"Повышенный AQI: {data['aqi']}")

        # Check anomaly
        anomaly_info = anomalies.get(dist_id, {})
        if anomaly_info.get("is_anomaly"):
            issues.append(f"Нейросетевой детектор: аномалия (confidence: {anomaly_info.get('confidence', 0):.0%})")

        if severity == "critical":
            critical_districts.append({"id": dist_id, "name": dist_name, "issues": issues, "data": data})
        elif severity == "warning" or issues:
            warning_districts.append({"id": dist_id, "name": dist_name, "issues": issues, "data": data})
        
        all_issues.append({
            "district_id": dist_id,
            "district_name": dist_name,
            "severity": severity,
            "issues": issues
        })

    # Build main analysis text
    now = datetime.now()
    
    # WHAT IS HAPPENING
    if critical_districts:
        what = f"Зафиксировано {len(critical_districts)} критических ситуации в районах: "
        what += ", ".join([d["name"] for d in critical_districts]) + ". "
        if critical_districts[0]["issues"]:
            what += critical_districts[0]["issues"][0] + "."
    elif warning_districts:
        what = f"Ситуация в городе требует внимания. Предупреждения в {len(warning_districts)} районах. "
        what += "Основные показатели близки к пороговым значениям."
    else:
        what = f"Обстановка в городе штатная. Все {len(current_data)} районов работают в нормальном режиме. Показатели в пределах нормы."

    # HOW CRITICAL
    if critical_districts:
        how_critical = f"ВЫСОКИЙ ПРИОРИТЕТ. Требуется немедленное реагирование."
        if forecast:
            peak_hours = [f for f in forecast[:6] if f["traffic_load"] > 80]
            if peak_hours:
                how_critical += f" LSTM-прогноз: перегрузка сохранится ещё {len(peak_hours)} часов."
    elif warning_districts:
        how_critical = f"СРЕДНИЙ ПРИОРИТЕТ. Ситуация под контролем, рекомендуется мониторинг."
        if forecast:
            how_critical += f" По прогнозу: улучшение ожидается через 2-3 часа."
    else:
        how_critical = "НИЗКИЙ ПРИОРИТЕТ. Плановый мониторинг. Следующий пик нагрузки по прогнозу: утренний час пик."

    # WHAT TO DO
    recommendations = []
    if critical_districts:
        d = critical_districts[0]
        traffic_sev = get_severity(d["data"]["traffic_load"], "traffic_load")
        aqi_sev = get_severity(d["data"]["aqi"], "aqi")
        
        if traffic_sev == "critical":
            recommendations.extend(TRAFFIC_RECOMMENDATIONS["critical"][:2])
        if aqi_sev == "critical":
            recommendations.extend(ECOLOGY_RECOMMENDATIONS["critical"][:2])
        if not recommendations:
            recommendations = TRAFFIC_RECOMMENDATIONS["critical"][:3]
    elif warning_districts:
        recommendations = TRAFFIC_RECOMMENDATIONS["warning"][:2]
        recommendations += ECOLOGY_RECOMMENDATIONS["warning"][:1]
    else:
        recommendations = [
            "Продолжить штатный мониторинг всех районов",
            "Подготовить ресурсы к ожидаемому часу пик",
            "Проверить готовность аварийных служб"
        ]

    overall_status = "critical" if critical_districts else ("warning" if warning_districts else "normal")

    return {
        "timestamp": now.isoformat(),
        "overall_status": overall_status,
        "critical_count": len(critical_districts),
        "warning_count": len(warning_districts),
        "what_happening": what,
        "how_critical": how_critical,
        "what_to_do": recommendations,
        "district_issues": all_issues,
    }

from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    kaios_log_level: str = "INFO"
    kaios_port: int = 8080

    # JWT
    jwt_secret: str = "change_me_in_prod"
    jwt_algorithm: str = "HS256"

    # Platform API
    platform_api_base: str = "http://backend:8000"

    # MQTT
    mqtt_host: str = "mosquitto"
    mqtt_port: int = 1883
    mqtt_username: Optional[str] = None
    mqtt_password: Optional[str] = None

    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()

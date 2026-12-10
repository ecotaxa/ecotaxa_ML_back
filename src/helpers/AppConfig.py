# -*- coding: utf-8 -*-
# This file is part of Ecotaxa, see license.md in the application root directory for license informations.
# Copyright (C) 2015-2022  Picheral, Colin, Irisson (UPMC-CNRS)
#
#
# Application configuration, in a file, pointed at with an env. variable. Or fully from env or defaults.
#

import configparser
import os
import shutil
import socket
from enum import StrEnum
from pathlib import Path
from typing import (
    Optional,
    Tuple,
    overload,
    Literal,
    List,
    Union,
)

# Env. variable
ENV_KEY = "APP_CONFIG"


def validate_directory(
    dir_path: Union[str, Path],
    check_read: bool = True,
    check_write: bool = True,
) -> int:
    """
    Validate that a directory exists and has the requested permissions.
    Returns the free space left on the device in bytes.
    """
    path = Path(dir_path)
    assert path.is_dir(), f"Directory '{dir_path}' does not exist."
    if check_read:
        assert os.access(path, os.R_OK), f"Directory '{dir_path}' is not readable."
    if check_write:
        assert os.access(path, os.W_OK), f"Directory '{dir_path}' is not writable."
    return shutil.disk_usage(path).free


class ConfigKey(StrEnum):
    """
    Standard configuration keys.
    """

    # DB connectivity
    DB_USER = "DB_USER"
    DB_PASSWORD = "DB_PASSWORD"
    DB_HOST = "DB_HOST"
    DB_PORT = "DB_PORT"
    DB_DATABASE = "DB_DATABASE"
    RO_DB_USER = "RO_DB_USER"
    RO_DB_PASSWORD = "RO_DB_PASSWORD"
    RO_DB_HOST = "RO_DB_HOST"
    RO_DB_PORT = "RO_DB_PORT"
    RO_DB_DATABASE = "RO_DB_DATABASE"
    # File & Directory paths
    VAULT_DIR = "VAULT_DIR"
    JOBS_DIR = "JOBS_DIR"
    MODELSAREA = "MODELSAREA"
    # ML worker settings
    BATCH_SIZE = "BATCH_SIZE"
    WORKERS = "WORKERS"
    # Server & Logging
    NO_TIME_LOG = "NO_TIME_LOG"


class Config(object):
    """
    The application configuration
    """

    _instance: Optional["Config"] = None

    KNOWN_CONFIG_KEYS = list(ConfigKey)

    def __new__(cls, *args, **kwargs) -> "Config":
        if cls._instance is None:
            instance = super(Config, cls).__new__(cls)
            instance._init_config()
            cls._instance = instance
        return cls._instance

    def _init_config(self) -> None:
        if ENV_KEY in os.environ:
            config_file = Path(os.environ[ENV_KEY])
        else:
            # For dev mode and tests
            config_file = Path("config.ini")
        # Config needs to be in an ini-like format
        config_parser = configparser.ConfigParser()
        if config_file.exists():
            config_parser.read(config_file)
        if "conf" in config_parser:
            self.parser = config_parser["conf"]
        else:
            # Empty config, all from env or defaults
            self.parser = {}  # type: ignore

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance (for testing or config reloading)."""
        cls._instance = None

    @overload
    def _get(
        self, key: str, default: Optional[str] = ..., mandatory: Literal[True] = ...
    ) -> str: ...

    @overload
    def _get(
        self, key: str, default: Optional[str] = ..., mandatory: Literal[False] = ...
    ) -> Optional[str]: ...

    def _get(
        self, key: str, default: Optional[str] = None, mandatory: bool = False
    ) -> Optional[str]:
        # Priority to environment variables
        if key in os.environ:
            return os.environ[key]
        val = self.parser.get(key, default)
        if mandatory:
            assert val is not None, f"Mandatory configuration key '{key}' is missing."
        return val

    def vault_dir(self) -> str:
        return self._get(ConfigKey.VAULT_DIR, mandatory=True)

    def models_dir(self) -> str:
        return self._get(ConfigKey.MODELSAREA, mandatory=True)

    def jobs_dir(self) -> str:
        return self._get(ConfigKey.JOBS_DIR, mandatory=True)

    def get_batch_size(self) -> int:
        val = self._get(ConfigKey.BATCH_SIZE)
        return int(val) if val else 64  # 16 consumes 800M, 2.5G for 64

    def get_workers(self) -> int:
        val = self._get(ConfigKey.WORKERS)
        return int(val) if val else 10

    def get_no_time_log(self) -> bool:
        return (self._get(ConfigKey.NO_TIME_LOG, "off") or "off").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

    # def common_folder(self) -> Optional[str]:
    #     return self._get("SERVERLOADAREA", mandatory=False)

    # def export_folder(self) -> Optional[str]:
    #     return self._get("FTPEXPORTAREA", mandatory=False)

    # def secret_key(self) -> str:
    #     return self._get("SECRET_KEY", mandatory=True)

    def get_db_address(self, read_only: bool = False) -> Tuple[str, int, str]:
        host = self._get(
            ConfigKey.RO_DB_HOST if read_only else ConfigKey.DB_HOST, mandatory=True
        )
        port_str = self._get(ConfigKey.RO_DB_PORT if read_only else ConfigKey.DB_PORT)
        port = int(port_str) if port_str else 5432
        db_name = self._get(
            ConfigKey.RO_DB_DATABASE if read_only else ConfigKey.DB_DATABASE,
            mandatory=True,
        )
        return host, port, db_name

    def get_db_credentials(self, read_only: bool = False) -> Tuple[str, str]:
        user = self._get(
            ConfigKey.RO_DB_USER if read_only else ConfigKey.DB_USER, mandatory=True
        )
        password = self._get(
            ConfigKey.RO_DB_PASSWORD if read_only else ConfigKey.DB_PASSWORD,
            mandatory=True,
        )
        return user, password

    # def get_thumbnails_limit(self) -> int:
    #     return int(self._get("THUMBSIZELIMIT", mandatory=True))

    # def get_app_manager(self) -> Tuple[str, str]:
    #     return self._get("APPMANAGER_NAME", mandatory=True), self._get(
    #         "APPMANAGER_EMAIL", mandatory=True
    #     )

    # def get_user_email_verification(self) -> Optional[str]:
    #     return self._get("USER_EMAIL_VERIFICATION")

    # def get_account_validation(self) -> Optional[str]:
    #     return self._get("ACCOUNT_VALIDATION")

    # def get_recaptchaid(self) -> Optional[str]:
    #     return self._get("RECAPTCHAID")

    # def get_recaptchasecret(self) -> Optional[str]:
    #     return self._get("RECAPTCHASECRET")

    # def get_all_in_one(self) -> Optional[str]:
    #     return self._get("ALL_IN_ONE")

    # def get_dir_mail_templates(self) -> Optional[str]:
    #     return self._get("DIR_MAIL_TEMPLATES")

    # def get_mailservice_secret_key(self) -> Optional[str]:
    #     return self._get("MAILSERVICE_SECRET_KEY")

    # def get_mailservice_salt(self) -> Optional[str]:
    #     return self._get("MAILSERVICE_SALT")

    # def get_sender_account(self) -> Optional[str]:
    #     # email address used in account management - 0 email - 1 pwd - 2 - dns - 3 port
    #     return self._get("SENDER_ACCOUNT")

    # def get_add_ticket(self) -> str:
    #     # string separator - separate  ticket number if ticket software is used and admin comment to user
    #     return (self._get("ADD_TICKET") or "").strip()

    # def get_account_validation_url(self) -> str:
    #     # TODO find a way to have multi request url ( list of identified url ???)
    #     url = self._get("SERVERURL", mandatory=True).strip()
    #     return url + ("/" if url[-1] != "/" else "")

    # def get_users_files_dir(self) -> str:
    #     # My files service
    #     return self._get("USERSFILESAREA", mandatory=True).strip()

    # def get_time_to_live(self) -> str:
    #     # My files service
    #     val = self._get("TIMETOLIVE", mandatory=True)
    #     return val.strip()

    # def get_cnf(self, key: str, default: Optional[str] = None) -> Optional[str]:
    #     # TODO: stop using so we can enumerate the keys
    #     return self._get(key, default)

    # def list_cnf(self) -> KeysView[str]:
    #     return self.parser.keys()

    # def get_max_captcha_token_length(self) -> int:
    #     return int(self._get("MAX_CAPTCHA_TOKEN_LENGTH", "4096"))

    # def get_max_upload_size(self) -> int:
    #     return int(self._get("MAX_UPLOAD_SIZE", "665600"))

    # DEFAULT_MIMETYPES = "application/zip,application/gzip,application/x-tar,text/plain,text/csv,text/tab-separated-values,image/jpeg,image/png,image/x-png,image/gif,image/tiff"

    # def get_accepted_mime_types(self) -> List[str]:
    #     ret = self._get("ACCEPTED_MIME_TYPES", self.DEFAULT_MIMETYPES)
    #     mimes = [r.strip() for r in ret.split(",")]
    #     return mimes

    # DEFAULT_ARCHIVES = "zip,tar,gzip,tar.gz,tar.bz2,tar.xz,gz"

    # def get_archive_extensions(self) -> List[str]:
    #     ret = self._get("ARCHIVE_EXTENSIONS", self.DEFAULT_ARCHIVES)
    #     extensions = [r.strip() for r in ret.split(",")]
    #     return extensions

    # def get_taxoserver_url(self) -> str:
    #     url = self._get("TAXOSERVER_URL", mandatory=True).strip()
    #     return url + ("/" if url[-1] != "/" else "")

    # def get_openid_config(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    #     """
    #     Return (client_id, client_secret, metadata_url) if all are present,
    #     or (None, None, None) if none are present.
    #     Raise an exception if only some are present.
    #     """
    #     client_id = self._get("OPENID_CLIENT_ID")
    #     client_secret = self._get("OPENID_CLIENT_SECRET")
    #     metadata_url = self._get("OPENID_METADATA_URL")
    #
    #     configs = [client_id, client_secret, metadata_url]
    #     if all(configs):
    #         return client_id, client_secret, metadata_url
    #     if not any(configs):
    #         return None, None, None
    #
    #     missing = []
    #     if not client_id:
    #         missing.append("OPENID_CLIENT_ID")
    #     if not client_secret:
    #         missing.append("OPENID_CLIENT_SECRET")
    #     if not metadata_url:
    #         missing.append("OPENID_METADATA_URL")
    #     raise ValueError(
    #         f"Inconsistent OpenID configuration. Missing: {', '.join(missing)}"
    #     )

    def validate(self) -> None:
        """
        Read all configuration values to ensure they are present and valid.
        """
        dirs_to_check: List[Tuple[Optional[str], bool, bool]] = [
            (self.vault_dir(), True, False),
            (self.jobs_dir(), True, True),
            # (self.common_folder(), False, True),
            # (self.export_folder(), True, False),
            (self.models_dir(), True, False),
            # (self.get_users_files_dir(), True, True),
        ]
        for d, check_read, check_write in dirs_to_check:
            if d is not None:
                validate_directory(d, check_read=check_read, check_write=check_write)

        db_address = self.get_db_address(read_only=False)
        ro_db_address = self.get_db_address(read_only=True)
        for host in [
            db_address[0],
            ro_db_address[0],
        ]:
            try:
                socket.gethostbyname(host)
            except socket.gaierror:
                assert False, f"DB host '{host}' is not reachable."

        self.get_db_credentials(read_only=False)
        self.get_db_credentials(read_only=True)
        self.get_batch_size()
        self.get_workers()
        # self.get_thumbnails_limit()
        # self.secret_key()
        # self.get_app_manager()
        # self.get_user_email_verification()
        # self.get_account_validation()
        # self.get_recaptchaid()
        # self.get_recaptchasecret()
        # self.get_all_in_one()
        # self.get_mailservice_secret_key()
        # self.get_mailservice_salt()
        # self.get_sender_account()
        # self.get_add_ticket()
        # self.get_account_validation_url()
        # self.get_time_to_live()
        # self.get_max_captcha_token_length()
        # self.get_max_upload_size()
        # self.get_taxoserver_url()
        # self.get_openid_config()
        # self.get_accepted_mime_types()
        # self.get_archive_extensions()

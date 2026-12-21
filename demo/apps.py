import os
import sys

from django.apps import AppConfig


class DemoConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'demo'

    def ready(self):
        # ---------------------------------------------------------------
        # Load the trained GPT checkpoint exactly ONCE at server startup,
        # not on every HTTP request (see demo/model_loader.py for why).
        #
        # Gotcha: `manage.py runserver` uses an auto-reloader that starts
        # TWO processes -- a lightweight parent that just watches files for
        # changes, and a child (marked with the RUN_MAIN=true env var) that
        # actually serves requests. AppConfig.ready() fires in BOTH, so
        # without this guard the ~800k-parameter model would be loaded
        # twice into memory for no reason. We only load in the child
        # (RUN_MAIN == 'true'), or immediately if the reloader isn't in use
        # at all (e.g. a production WSGI server, or `runserver --noreload`).
        # ---------------------------------------------------------------
        is_runserver = "runserver" in sys.argv
        uses_reloader = is_runserver and "--noreload" not in sys.argv
        is_reloader_child = os.environ.get("RUN_MAIN") == "true"

        if uses_reloader and not is_reloader_child:
            return  # this is the watcher parent process -- skip

        from . import model_loader
        model_loader.load()

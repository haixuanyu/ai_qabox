from sqladmin import Admin, ModelView
from sqladmin.authentication import AuthenticationBackend
from starlette.requests import Request
from wtforms import SelectField
from models import Question
from config import ADMIN_KEY


class AdminAuth(AuthenticationBackend):
    async def login(self, request: Request) -> bool:
        form = await request.form()
        if form.get("username") == "admin" and form.get("password") == ADMIN_KEY:
            request.session.update({"token": "authenticated"})
            request.session.max_age = None
            return True
        return False

    async def logout(self, request: Request) -> bool:
        request.session.clear()
        return True

    async def authenticate(self, request: Request) -> bool:
        return request.session.get("token") == "authenticated"


class QuestionAdmin(ModelView, model=Question):
    column_list = [Question.id, Question.query, Question.answer, Question.visibility, Question.created_at]
    column_searchable_list = [Question.query]
    column_sortable_list = [Question.id, Question.created_at]
    column_default_sort = [(Question.id, True)]
    column_editable_list = [Question.answer, Question.visibility]
    form_columns = [Question.answer, Question.visibility]
    form_overrides = {"visibility": SelectField}
    form_args = {
        "visibility": {
            "choices": [("public", "公开"), ("chat_only", "对话专属")],
            "coerce": str,
            "label": "类型",
        },
    }
    can_create = False
    can_delete = True
    name = "问题"
    name_plural = "问题管理"
    column_labels = {
        "id": "ID",
        "query": "问题",
        "answer": "回答",
        "visibility": "类型",
        "created_at": "提交时间",
    }
    column_formatters = {
        Question.visibility: lambda m, a: "对话专属" if m.visibility == "chat_only" else "公开",
    }


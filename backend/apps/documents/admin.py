from django.contrib import admin
from .models import AnalystFeedback, Case, DocumentSubmission, EvidenceItem, EvidenceLink, SplitPage, AuditLog, StampSignatureRegistry

admin.site.register(Case)
admin.site.register(DocumentSubmission)
admin.site.register(SplitPage)
admin.site.register(EvidenceItem)
admin.site.register(EvidenceLink)
admin.site.register(AnalystFeedback)
admin.site.register(AuditLog, StampSignatureRegistry)

admin.site.register(AuditLog)

{{ name | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :show-inheritance:

{% if fullname not in everywhere %}
.. minigallery:: {{ fullname }}
   :add-heading: Gallery examples using ``{{ objname }}``
   :heading-level: ^
{% endif %}

{% set own = own_members(module, objname, methods | reject("eq", "__init__") | list) %}
{% set called = service_members.get(fullname, ()) %}
{% set public = own | reject("in", called) | list %}
{% set internal = own | select("in", called) | list %}
{% if public %}
.. rubric:: {{ _("Methods") }}

.. autosummary::
   :toctree:
   :nosignatures:
{% for item in public %}
   ~{{ name }}.{{ item }}
{%- endfor %}
{% endif %}

{% if internal %}
.. rubric:: Called by the service

.. autosummary::
   :toctree:
   :nosignatures:
{% for item in internal %}
   ~{{ name }}.{{ item }}
{%- endfor %}
{% endif %}

{% set remaining = remaining_attributes(module, objname, attributes) %}
{% if remaining %}
.. rubric:: {{ _("Other attributes") }}

.. autosummary::
   :toctree:
   :nosignatures:
{% for item in remaining %}
   ~{{ name }}.{{ item }}
{%- endfor %}
{% endif %}

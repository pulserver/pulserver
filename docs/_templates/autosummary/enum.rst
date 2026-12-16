{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:
   :undoc-members:
   :show-inheritance:

{% if fullname not in everywhere %}
.. minigallery:: {{ fullname }}
   :add-heading: Gallery examples using ``{{ objname }}``
   :heading-level: ^
{% endif %}

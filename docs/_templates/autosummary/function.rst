{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. autofunction:: {{ objname }}

{% if fullname not in everywhere %}
.. minigallery:: {{ fullname }}
   :add-heading: Gallery examples using ``{{ objname }}``
   :heading-level: ^
{% endif %}

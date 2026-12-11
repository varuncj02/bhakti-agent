"""Seed question bank v0: 47 questions across 9 groups, 201 answer options.

Every question follows the Phase 1 rules:
- Answerable from one verse (context-scope questions may use +/- 2 neighboring verses).
- Records only what the text says, never importing later sectarian commentaries.
- Has an explicit default option meaning "nothing here".
- Doctrine questions are strict and require an explicit statement (epithets do not count).
"""

from __future__ import annotations

from profile_embed.models import GateCondition, QuestionBank, QuestionSpec


def _yn(
    qid: str,
    group: str,
    prompt_question: str,
    definition: str,
    *,
    strict: bool = False,
    pass_num: int = 1,
    gate: GateCondition | None = None,
) -> QuestionSpec:
    return QuestionSpec(
        qid=qid,
        group=group,
        prompt_question=prompt_question,
        definition=definition,
        options=["no", "yes"],
        default_option="no",
        scope="verse",
        strict=strict,
        pass_num=pass_num,  # type: ignore[arg-type]
        gate=gate or GateCondition(kind="always"),
    )


def build_seed_bank() -> QuestionBank:
    """Construct the exact 47-question, 201-option seed bank v0 with permanent IDs."""
    hanuman_present_gate = GateCondition(
        kind="dim_not_default",
        source_dim="hanuman_role",
        min_prob=0.5,
    )
    narrative_gate = GateCondition(
        kind="dim_in_options",
        source_dim="verse_function",
        allowed_options=["narrative_action", "dialogue", "description"],
        min_prob=0.5,
    )
    vayu_stuti_gate = GateCondition(
        kind="scripture_in",
        scriptures=["Vayu Stuti", "Vāyu Stuti", "vayu_stuti"],
    )

    questions: list[QuestionSpec] = [
        # --- WHO (6 questions, 52 options) ---
        QuestionSpec(
            qid="speaker",
            group="Who",
            prompt_question="Who is speaking the verse?",
            definition=(
                "Identify the speaker of the target verse using nearby context if needed. "
                "Use 'narrator' for third-person epic narration (e.g. Vālmīki or narrator voice) "
                "and 'poet_devotee' for first-person hymns/prayers by the composer (e.g. Tulsīdās, Trivikrama). "
                "If a character speaks inside quoted narration, pick that character."
            ),
            options=[
                "narrator",
                "poet_devotee",
                "hanuman",
                "rama",
                "sita",
                "lakshmana",
                "ravana",
                "sugriva",
                "jambavan",
                "angada",
                "vibhishana",
                "shiva",
                "parvati",
                "other_deity",
                "other_character",
            ],
            default_option="narrator",
            scope="context",
        ),
        QuestionSpec(
            qid="addressee",
            group="Who",
            prompt_question="Who is the verse spoken to?",
            definition=(
                "Identify who is directly addressed in the target verse using nearby context if needed. "
                "Use 'none' for pure third-person narration with no addressee. Use 'listeners_or_reader' "
                "when the poet addresses devotees, the audience, or their own mind."
            ),
            options=[
                "none",
                "listeners_or_reader",
                "hanuman",
                "rama",
                "sita",
                "lakshmana",
                "ravana",
                "sugriva",
                "vanara_group",
                "rakshasa_group",
                "shiva",
                "parvati",
                "other_deity",
                "other_character",
            ],
            default_option="none",
            scope="context",
        ),
        QuestionSpec(
            qid="hanuman_role",
            group="Who",
            prompt_question="What is Hanuman's main role in the target verse?",
            definition=(
                "Choose Hanuman's primary role within the target verse itself: 'absent' if not referenced; "
                "'mentioned' if only named in passing; 'acting' if performing a physical/mental action; "
                "'speaking' if uttering words in this verse; 'addressed' if spoken to; "
                "'praised_or_described' if qualities, form, or glory are being extolled."
            ),
            options=[
                "absent",
                "mentioned",
                "acting",
                "speaking",
                "addressed",
                "praised_or_described",
            ],
            default_option="absent",
            scope="verse",
        ),
        QuestionSpec(
            qid="rama_role",
            group="Who",
            prompt_question="What is Rāma's main role in the target verse?",
            definition=(
                "Choose Rāma's primary role within the target verse itself: 'absent' if not referenced; "
                "'mentioned' if only named in passing; 'acting' if performing an action; 'speaking' if uttering words; "
                "'addressed' if spoken to; 'praised_or_described' if his form, virtues, or divinity are described."
            ),
            options=[
                "absent",
                "mentioned",
                "acting",
                "speaking",
                "addressed",
                "praised_or_described",
            ],
            default_option="absent",
            scope="verse",
        ),
        QuestionSpec(
            qid="sita_role",
            group="Who",
            prompt_question="What is Sītā's main role in the target verse?",
            definition=(
                "Choose Sītā's primary role within the target verse itself: 'absent' if not referenced; "
                "'mentioned' if only named in passing; 'acting' if performing an action; 'speaking' if uttering words; "
                "'addressed' if spoken to; 'praised_or_described' if her form, state, or virtues are described."
            ),
            options=[
                "absent",
                "mentioned",
                "acting",
                "speaking",
                "addressed",
                "praised_or_described",
            ],
            default_option="absent",
            scope="verse",
        ),
        QuestionSpec(
            qid="vayu_form",
            group="Who",
            prompt_question="Which form of Vāyu is this Vāyu Stuti verse about?",
            definition=(
                "Asked only in Vāyu Stuti. Identify whether the verse focuses specifically on Hanuman (first avatāra), "
                "Bhīma (second avatāra), Madhva/Ānandatīrtha (third avatāra), Vāyu/Mukhyaprāṇa in general, "
                "or 'not_applicable' (e.g. Nakha Stuti framing verses praising Narasiṃha)."
            ),
            options=["not_applicable", "hanuman", "bhima", "madhva", "vayu_general"],
            default_option="not_applicable",
            scope="verse",
            pass_num=2,
            gate=vayu_stuti_gate,
        ),
        # --- FORM (2 questions, 12 options) ---
        QuestionSpec(
            qid="verse_function",
            group="Form",
            prompt_question="What is the main literary/rhetorical function of the verse?",
            definition=(
                "Pick the single dominant function of the target verse: 'narrative_action' (plot events), "
                "'dialogue' (spoken conversation), 'description' (scene/person/nature imagery), "
                "'praise_stuti' (hymnic praise/glorification), 'doctrinal_teaching' (philosophical/theological instruction), "
                "'phalashruti' (promised fruits/benefits of reciting or hearing), 'prayer_petition' (request for aid/grace), "
                "'invocation_mangala' (auspicious opening benediction), 'colophon_meta' (chapter closing/author signature), or 'other'."
            ),
            options=[
                "narrative_action",
                "dialogue",
                "description",
                "praise_stuti",
                "doctrinal_teaching",
                "phalashruti",
                "prayer_petition",
                "invocation_mangala",
                "colophon_meta",
                "other",
            ],
            default_option="other",
            scope="verse",
        ),
        _yn(
            "epithet_dense",
            "Form",
            "Is the verse mostly a string of names or epithets?",
            "Answer 'yes' only if half or more of the verse consists of vocatives, titles, or honorific epithets rather than narrative action or argument.",
        ),
        # --- STORY (2 questions, 34 options) ---
        QuestionSpec(
            qid="event",
            group="Story",
            prompt_question="Which Hanuman-related narrative event is taking place?",
            definition=(
                "Using nearby context if needed, pick the specific narrative episode occurring in this verse. "
                "Choose 'none' if the verse is non-narrative or unrelated to these Hanuman episodes; "
                "choose 'other_episode' if it is a concrete narrative event not listed."
            ),
            options=[
                "none",
                "hanuman_birth_childhood",
                "first_meeting_rama",
                "search_party_setout",
                "jambavan_reminds_power",
                "leap_departure",
                "ocean_obstacles",
                "entering_lanka",
                "searching_lanka",
                "finding_sita",
                "conversation_with_sita",
                "giving_ring_or_token",
                "destroying_grove",
                "combat_in_lanka",
                "captured_bound",
                "ravana_court",
                "burning_lanka",
                "return_and_report",
                "bridge_or_war",
                "herb_mountain",
                "after_war_coronation",
                "other_episode",
            ],
            default_option="none",
            scope="context",
            pass_num=2,
            gate=narrative_gate,
        ),
        QuestionSpec(
            qid="location",
            group="Story",
            prompt_question="Where does the scene in this verse take place?",
            definition=(
                "Using nearby context if needed, identify the physical or cosmic setting of the verse. "
                "Choose 'no_scene' for abstract prayers, hymns, phalaśruti, or colophons without a narrative setting."
            ),
            options=[
                "no_scene",
                "kishkindha",
                "mahendra_mountain",
                "ocean_or_sky",
                "lanka_city",
                "ashoka_grove",
                "ravana_palace_or_court",
                "battlefield",
                "ayodhya",
                "forest_other",
                "heavenly_or_cosmic",
                "other",
            ],
            default_option="no_scene",
            scope="context",
        ),
        # --- QUALITIES (11 questions, 22 options; Pass 2 gated on Hanuman present) ---
        _yn(
            "q_strength",
            "Qualities",
            "Does the verse show or praise Hanuman's physical strength, might, or valor?",
            "Answer 'yes' when the verse explicitly describes physical power, crushing foes, lifting mountains, or heroic might of Hanuman.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_speed_leap",
            "Qualities",
            "Does the verse show or praise Hanuman's speed, flight, or leaping?",
            "Answer 'yes' when the verse explicitly mentions Hanuman flying, crossing the sky/ocean, or moving with wind-like swiftness.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_service",
            "Qualities",
            "Does the verse show Hanuman's selfless service or devotion to Rāma's mission?",
            "Answer 'yes' when Hanuman acts as Rāma's messenger/servant or executes Rāma's work with dedication.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_wisdom_speech",
            "Qualities",
            "Does the verse show Hanuman's wisdom, learning, eloquence, or discernment?",
            "Answer 'yes' when the verse highlights Hanuman's mastery of language, scriptures, grammar, persuasion, or prudent judgment.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_self_control",
            "Qualities",
            "Does the verse show Hanuman's self-control, celibacy, or restraint of senses/anger?",
            "Answer 'yes' when the verse explicitly shows restraint over passion, temptation, anger, or senses (brahmacarya / jitendriya).",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_humility",
            "Qualities",
            "Does the verse show Hanuman's humility, modesty, or deference?",
            "Answer 'yes' when Hanuman bows, shrinks in reverence, minimizes his own credit, or speaks humbly before elders, Sītā, or Rāma.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_strategy",
            "Qualities",
            "Does the verse show Hanuman's cleverness, planning, espionage, or tactical skill?",
            "Answer 'yes' when Hanuman weighs options, disguises himself, gathers intelligence, or executes a deliberate stratagem.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_siddhi",
            "Qualities",
            "Does the verse show Hanuman using or possessing supernatural powers (siddhis, size-changing)?",
            "Answer 'yes' when the verse mentions growing/shrinking at will (aṇimā, mahimā), granting/holding siddhis, or miraculous yogic powers.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_fearless",
            "Qualities",
            "Does the verse show Hanuman's fearlessness or courage in the face of danger?",
            "Answer 'yes' when Hanuman stands undaunted before demons, weapons, Rāvaṇa, or perils, or is praised as fearless.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_protector",
            "Qualities",
            "Does the verse depict Hanuman as a protector, rescuer, or remover of distress?",
            "Answer 'yes' when Hanuman shields devotees, rescues allies, or removes fear, ghosts, disease, or danger.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        _yn(
            "q_grief_doubt",
            "Qualities",
            "Does the verse show Hanuman experiencing grief, despair, or self-doubt?",
            "Answer 'yes' when Hanuman laments, despairs of finding Sītā, worries about failure, or experiences sorrow.",
            pass_num=2,
            gate=hanuman_present_gate,
        ),
        # --- DEVOTION (11 questions, 22 options) ---
        _yn(
            "b_shravana",
            "Devotion",
            "Does the verse depict or recommend hearing God's stories or glories (śravaṇa)?",
            "Answer 'yes' only when listening to or hearing sacred tales, names, or teachings is explicitly depicted or recommended.",
        ),
        _yn(
            "b_kirtana",
            "Devotion",
            "Does the verse depict or recommend singing, chanting, or recounting God's glories (kīrtana)?",
            "Answer 'yes' when singing, reciting aloud, or praising God's deeds/names is explicitly shown or urged.",
        ),
        _yn(
            "b_smarana",
            "Devotion",
            "Does the verse depict or recommend remembering or meditating on God (smaraṇa)?",
            "Answer 'yes' when holding God in the heart/mind, constant remembrance, or contemplation is explicitly mentioned.",
        ),
        _yn(
            "b_padasevana",
            "Devotion",
            "Does the verse depict or recommend serving God's feet (pādasevana)?",
            "Answer 'yes' when tending, holding, or taking refuge at the lotus feet of the deity/guru is explicitly mentioned.",
        ),
        _yn(
            "b_archana",
            "Devotion",
            "Does the verse depict or recommend ritual worship or offerings (arcana)?",
            "Answer 'yes' when pūjā, flowers, lamps, incense, or formal ritual adoration is explicitly depicted or prescribed.",
        ),
        _yn(
            "b_vandana",
            "Devotion",
            "Does the verse depict or recommend bowing, prostration, or obeisance (vandana)?",
            "Answer 'yes' when physical bowing, folded palms (añjali), or verbal salutation (namas) is explicitly stated.",
        ),
        _yn(
            "b_dasya",
            "Devotion",
            "Does the verse depict or recommend servant-devotion (dāsya bhakti)?",
            "Answer 'yes' when a figure explicitly identifies as God's servant/messenger or extols humble servitude to God.",
        ),
        _yn(
            "b_sakhya",
            "Devotion",
            "Does the verse depict or recommend friendship or companionship with God (sakhya)?",
            "Answer 'yes' when intimate friendship, brotherhood, or affectionate companionship with God is explicitly shown.",
        ),
        _yn(
            "b_atmanivedana",
            "Devotion",
            "Does the verse depict or recommend total self-surrender to God (ātmanivedana / prapatti)?",
            "Answer 'yes' when complete offering of oneself, taking sole refuge (śaraṇāgati), or abandoning self-will to God is explicitly stated.",
        ),
        _yn(
            "b_name_power",
            "Devotion",
            "Does the verse assert or demonstrate the saving power of God's name?",
            "Answer 'yes' when uttering or remembering Rāma's or God's name is explicitly credited with power, protection, or liberation.",
        ),
        _yn(
            "b_grace",
            "Devotion",
            "Does the verse depict or highlight divine grace (kṛpā / prasāda) toward a devotee?",
            "Answer 'yes' when God's compassion, blessing, or unmerited favor rescuing or uplifting a devotee is explicitly stated.",
        ),
        # --- DOCTRINE (5 strict questions, 24 options) ---
        QuestionSpec(
            qid="d_hanuman_nature",
            group="Doctrine",
            prompt_question="Does the verse make an explicit doctrinal claim about what Hanuman ontologically is?",
            definition=(
                "STRICT: Require an explicit ontological or theological claim in the target verse. "
                "Do NOT count routine epithets used as names (e.g. 'son of Vāyu', 'Māruti'). "
                "Choose 'no_claim' unless the verse explicitly states Hanuman is a servant distinct from God, "
                "non-dual/one with Rāma or Brahman, a form/avatāra of Śiva/Rudra, an incarnation of Vāyu/Mukhyaprāṇa, or combines several claims."
            ),
            options=[
                "no_claim",
                "servant_distinct_from_god",
                "one_with_rama_or_brahman",
                "form_of_shiva_rudra",
                "form_of_vayu_mukhyaprana",
                "several_claims",
            ],
            default_option="no_claim",
            scope="verse",
            strict=True,
        ),
        QuestionSpec(
            qid="d_rama_nature",
            group="Doctrine",
            prompt_question="Does the verse make an explicit doctrinal claim about Rāma's divine nature?",
            definition=(
                "STRICT: Choose 'no_claim' unless the verse explicitly asserts Rāma is supreme Brahman/Absolute Reality "
                "('supreme_brahman'), Viṣṇu/Nārāyaṇa or his avatāra ('vishnu_or_avatara'), or explicitly states 'both'. "
                "Routine royal praise or narrative references do not count."
            ),
            options=["no_claim", "supreme_brahman", "vishnu_or_avatara", "both"],
            default_option="no_claim",
            scope="verse",
            strict=True,
        ),
        QuestionSpec(
            qid="d_self_god_relation",
            group="Doctrine",
            prompt_question="Does the verse make an explicit claim about how the individual self (jīva) relates to God?",
            definition=(
                "STRICT: Choose 'no_claim' unless the verse explicitly states that the self and God are 'distinct' (dvaita), "
                "'identical' (advaita), 'part_whole' (aṃśa-aṃśin / viśiṣṭādvaita), or 'graded_by_viewpoint' "
                "(e.g. by body-consciousness servant, by jīva part, by ātman identical)."
            ),
            options=["no_claim", "distinct", "identical", "part_whole", "graded_by_viewpoint"],
            default_option="no_claim",
            scope="verse",
            strict=True,
        ),
        QuestionSpec(
            qid="d_liberation_means",
            group="Doctrine",
            prompt_question="Does the verse explicitly name a means to liberation (mokṣa)?",
            definition=(
                "STRICT: Choose 'no_claim' unless the verse explicitly states that a specific path leads to liberation/freedom "
                "from saṃsāra: 'devotion', 'knowledge' (jñāna), 'grace', 'name_recitation', 'action_duty' (karma/dharma), or 'several'."
            ),
            options=[
                "no_claim",
                "devotion",
                "knowledge",
                "grace",
                "name_recitation",
                "action_duty",
                "several",
            ],
            default_option="no_claim",
            scope="verse",
            strict=True,
        ),
        _yn(
            "d_maya",
            "Doctrine",
            "Does the verse explicitly describe the world or phenomena as māyā (illusion/cosmic power)?",
            "STRICT: Answer 'yes' only if the verse explicitly refers to māyā, cosmic illusion, or the illusory appearance of the world; otherwise 'no'.",
            strict=True,
        ),
        # --- MOOD (1 question, 11 options) ---
        QuestionSpec(
            qid="rasa",
            group="Mood",
            prompt_question="What is the dominant aesthetic mood (rasa) of the target verse?",
            definition=(
                "Pick the single dominant rasa clearly expressed by the verse: 'vira' (heroic), 'adbhuta' (wonder), "
                "'karuna' (compassion/grief), 'raudra' (fury), 'bhayanaka' (terror), 'shanta' (peace/detachment), "
                "'shringara' (romantic/beauty), 'hasya' (humor), 'bibhatsa' (revulsion), 'bhakti' (devotional love/reverence), "
                "or 'none_clear' if neutral/factual."
            ),
            options=[
                "none_clear",
                "vira",
                "adbhuta",
                "karuna",
                "raudra",
                "bhayanaka",
                "shanta",
                "shringara",
                "hasya",
                "bibhatsa",
                "bhakti",
            ],
            default_option="none_clear",
            scope="verse",
        ),
        # --- PRACTICE (4 questions, 14 options) ---
        _yn(
            "p_recitation",
            "Practice",
            "Does the verse mention or prescribe reciting, reading, or chanting this text/hymn?",
            "Answer 'yes' when reciting, reading, or repeating the hymn/chapter is explicitly mentioned (often in phalaśruti).",
        ),
        _yn(
            "p_ritual",
            "Practice",
            "Does the verse mention concrete ritual steps, vows, timing, or worship rules?",
            "Answer 'yes' when specific ritual procedures, fasting, bathing, offerings, or prescribed counts/times are mentioned.",
        ),
        _yn(
            "p_mantra",
            "Practice",
            "Does the verse contain or explicitly name a mantra or sacred formula?",
            "Answer 'yes' only if an explicit mantra, bīja syllable, or named sacred formula is cited or prescribed.",
        ),
        QuestionSpec(
            qid="p_benefit",
            group="Practice",
            prompt_question="What specific benefit (phala) is promised to the devotee or reciter?",
            definition=(
                "Pick the benefit explicitly promised in the verse, or 'none' if no benefit is promised. "
                "Use 'several' when two or more distinct categories of benefit are explicitly promised."
            ),
            options=[
                "none",
                "protection_fearlessness",
                "health",
                "obstacle_removal",
                "success_victory",
                "wisdom_strength",
                "liberation",
                "several",
            ],
            default_option="none",
            scope="verse",
        ),
        # --- CONTENT (5 questions, 10 options) ---
        _yn(
            "c_battle",
            "Content",
            "Does the verse depict combat, weapons, or fighting?",
            "Answer 'yes' when physical fighting, weapons, blows, wounds, or military clashes occur in the verse.",
        ),
        _yn(
            "c_nature",
            "Content",
            "Does the verse contain a notable description of nature, landscapes, sky, ocean, or gardens?",
            "Answer 'yes' when trees, mountains, ocean, moon, seasons, animals, or natural scenery are actively described.",
        ),
        _yn(
            "c_ethics",
            "Content",
            "Does the verse state a moral, ethical, or dharma rule/principle?",
            "Answer 'yes' when the verse articulates a principle of duty, righteousness, royal/messenger ethics, or right conduct.",
        ),
        _yn(
            "c_boon_curse",
            "Content",
            "Does the verse mention a boon, curse, or sacred vow?",
            "Answer 'yes' when a divine boon (vara), curse (śāpa), or solemn oath is granted, invoked, or recalled.",
        ),
        _yn(
            "c_cosmology",
            "Content",
            "Does the verse describe cosmic realms, creation, celestial worlds, or metaphysical cosmology?",
            "Answer 'yes' when lokas (heavens/underworlds), cosmic ages, creation/dissolution, or universal structure are described.",
        ),
    ]

    bank = QuestionBank(version="v0", questions=questions)
    bank.ensure_option_ids()
    return bank

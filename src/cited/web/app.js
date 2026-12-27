// The page of Cited. Nothing from the model or from the acts is ever parsed as HTML: it all goes through text nodes.

const $ = (id) => document.getElementById(id)
const COLOURS = 4 // highlighters in style.css
const LONG = 1500 // a longer section is cut around its quote

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props)
  node.append(...children)
  return node
}

let run = null // the question on the desk: { question, draft, proof, law, reviewId }
let asking = null // stops the last question when a new one is asked

// ---- Asking ----

async function ask(question) {
  asking?.abort()
  asking = new AbortController()
  const { signal } = asking
  const started = performance.now()
  run = { question }
  clear(question)
  try {
    const response = await fetch('ask/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, model: $('model').value || null }),
      signal,
    })
    if (!response.ok) return without((await response.json()).detail)
    for await (const step of lines(response.body)) tell(step, started)
  } catch (error) {
    if (!signal.aborted) without({ message: 'The server did not answer. Try again in a moment.' })
  }
}

async function* lines(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader()
  let rest = ''
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    const whole = (rest + part.value).split('\n')
    rest = whole.pop()
    for (const line of whole) yield JSON.parse(line)
  }
}

/** One step of the run, as the server reports it. */
function tell(step, started) {
  if (step.step === 'plan') {
    if (step.in_scope) note('Plan', 'The acts cover this. Also searching for ', ...list(step.searches.map((s) => `“${s}”`)), '.')
    say(step.in_scope ? 'Searching the acts' : '')
  }
  if (step.step === 'retrieve') {
    run.sections = step.sections.map((s) => s.section)
    note('Search', `${step.sections.length} sections found: `, ...list(run.sections), '.')
    $('law').replaceChildren(el('ul', { className: 'found' }, ...step.sections.map((s) => el('li', {}, el('b', {}, s.section), ` ${s.title}`))))
    say('Writing a draft from these sections')
  }
  if (step.step === 'verify') {
    const which = run.drafts ? 'Second draft' : 'First draft'
    run.drafts = true
    if (step.problems.length) note(which, 'Sent back with the note: ', ...list(step.problems), '.')
    else note(which, 'Nothing to object to.')
    if (step.draft) show(step)
    say(step.problems.length ? 'The draft failed the check. Trying once more' : '')
  }
  if (step.step === 'error') without(step)
  if (step.result) finish(step.result, started)
}

function finish(result, started) {
  document.body.classList.remove('busy')
  const seconds = ((performance.now() - started) / 1000).toFixed(1)
  if (result.status === 'refused') {
    write(result.answer)
    $('law').replaceChildren(el('p', { className: 'empty' }, 'Nothing to show. PIPEDA and the PCMLTFA are about personal information and money laundering, and this question is about something else.'))
    note('Refused', `after ${seconds} seconds.`)
    return say('The acts do not cover this question')
  }
  if (result.status === 'needs_review') {
    run.reviewId = result.review_id
    $('review').hidden = false
    $('hint').hidden = true
    note('Stopped', `after ${seconds} seconds, until a person has decided.`)
    return say('Two drafts failed the check. A person has to decide')
  }
  note('Shown', `after ${seconds} seconds.`)
  say('The answer passed the check')
}

/** No answer: say why, and show the closest sections instead. */
function without({ message, found = [] }) {
  document.body.classList.remove('busy')
  write(message)
  $('law').replaceChildren(...found.map((law, i) => section(law.section, law, null, 0, found[i - 1])))
  say(found.length ? 'No answer this time. These sections come closest' : message)
}

// ---- The desk ----

function clear(question) {
  document.body.classList.add('busy')
  $('asked').textContent = question
  $('law').replaceChildren()
  $('steps').replaceChildren()
  $('run').hidden = false
  write('')
  say('Reading the question')
  // On a phone the desk is below the fold: go to where something is about to happen
  if ($('asked').getBoundingClientRect().bottom > innerHeight * 0.75) $('status').scrollIntoView({ block: 'start' })
}

function write(text) {
  $('answer').textContent = text
  $('answer').contentEditable = 'false'
  $('quotes').replaceChildren()
  for (const id of ['verdict', 'hint', 'review']) $(id).hidden = true
  mark([])
}

/** A checked draft: the answer and its quotes on the pad, the sections they come from beside it. */
function show({ draft, proof, law, problems }) {
  run = { ...run, draft, proof, law }
  write(draft.answer)
  $('quotes').replaceChildren(
    ...draft.citations.map((citation, i) => {
      const quote = el('q', { textContent: citation.quote })
      editable(quote, `Quote from ${citation.section}`)
      return el('li', { className: `c${i % COLOURS}` }, el('cite', {}, citation.section), ' ', quote)
    }),
  )
  editable($('answer'))
  $('hint').hidden = false
  judge({ ...proof, problems }, true)
}

function editable(node, label) {
  node.contentEditable = 'plaintext-only'
  if (node.contentEditable !== 'plaintext-only') node.contentEditable = 'true'
  node.spellcheck = false
  if (label) {
    node.role = 'textbox'
    node.ariaLabel = label
  }
}

/** Paint a report: colours on the pad and in the law, the three checks, and the stamp. */
function judge(proof, fresh = false) {
  const { citations, numbers, problems } = proof
  const place = (value) => citations.findIndex((c) => c.numbers.some((n) => n.value === value))
  mark(numbers.map((n) => ({ ...n, colour: n.proved ? Math.max(place(n.value), 0) % COLOURS : 'wrong' })))
  ;[...$('quotes').children].forEach((item, i) => item.classList.toggle('wrong', !citations[i]?.place))

  const sections = citations.map((citation, i) => ({ citation, i, law: run.law[citation.section] })).filter(({ law }) => law)
  $('law').replaceChildren(...sections.map(({ citation, i, law }, k) => section(citation.section, law, citation, i, sections[k - 1]?.law, fresh)))

  const invented = [...new Set(numbers.filter((n) => !n.proved).map((n) => $('answer').textContent.slice(...n.place)))]
  const lost = citations.filter((c) => !c.place).length
  const checks = [
    [citations.length && citations.every((c) => c.known), 'The section came up in the search', 'It cites no section that came up in the search'],
    [citations.length && !lost, 'The quote is in it, word for word', lost > 1 ? `${lost} quotes are not in the act` : 'That is not what the act says'],
    [!invented.length, 'Every number is in the cited text', `${invented.join(' and ')} ${invented.length > 1 ? 'are' : 'is'} nowhere in the cited text`],
  ]
  $('checks').replaceChildren(...checks.map(([ok, yes, no]) => el('li', { className: ok ? 'ok' : 'bad' }, ok ? yes : no)))
  $('verdict').hidden = false
  stamp(problems.length ? 'Sent back' : 'Checked')
}

function stamp(text) {
  const old = $('stamp')
  if (old.textContent === text) return
  const next = el('strong', { id: 'stamp', className: `stamp ${text === 'Checked' ? 'ok' : 'bad'}`, textContent: text })
  old.replaceWith(next) // a new element, so that it lands again
}

/** Numbers in the answer get the colour of the section that proves them. Ranges leave the text itself, and the caret, alone. */
function mark(numbers) {
  if (!CSS.highlights) return
  CSS.highlights.clear()
  const groups = Map.groupBy(numbers, (n) => `number-${n.colour}`)
  for (const [name, places] of groups) CSS.highlights.set(name, new Highlight(...places.map((n) => range($('answer'), ...n.place))))
}

function range(root, from, to) {
  const found = new Range()
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  let passed = 0
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const end = passed + node.length
    if (from >= passed && from <= end) found.setStart(node, from - passed)
    if (to >= passed && to <= end) found.setEnd(node, to - passed)
    passed = end
  }
  return found
}

/** A section like the printed act shows it: the act and its part above, the marginal note beside the text. */
function section(id, law, citation, i, before, fresh = false) {
  const heading = law.act !== before?.act || law.part !== before?.part
  const [act, ...number] = id.split(' ')
  const text = el('p', { className: fresh ? 'text fresh' : 'text' })
  fill(text, law.text, citation)
  return el(
    'article',
    { className: `c${i % COLOURS}` },
    heading ? el('p', { className: 'head' }, law.act, law.part ? el('span', {}, law.part) : '') : '',
    el('p', { className: 'margin' }, law.title),
    el('h3', {}, `${act} `, el('b', {}, number.join(' '))),
    text,
    el('a', { href: law.url, className: 'official' }, 'Official text'),
  )
}

function fill(node, text, citation, whole = false) {
  const [from, to] = citation?.place ?? [0, 0]
  const cut = !whole && text.length > LONG
  const start = cut ? Math.max(0, text.lastIndexOf(' ', Math.max(from - 450, 0)) + 1) : 0
  const end = cut ? text.indexOf(' ', Math.min(Math.max(to, start) + 700, text.length)) : -1
  const [first, last] = [start, end < 0 ? text.length : end]

  // Cut at every place where the look changes, then walk through the pieces
  const numbers = citation?.numbers ?? []
  const breaks = paragraphs(text)
  const cuts = [first, last, from, to, ...breaks, ...numbers.flatMap((n) => n.place)]
  const edges = [...new Set(cuts)].filter((at) => at >= first && at <= last).sort((a, b) => a - b)
  const pen = el('mark')
  node.replaceChildren(first > 0 ? '… ' : '')
  for (let k = 0; k < edges.length - 1; k++) {
    const [a, b] = [edges[k], edges[k + 1]]
    const quoted = citation?.place && a >= from && b <= to
    if (quoted && !pen.isConnected) node.append(pen)
    const into = quoted ? pen : node
    if (breaks.includes(a) && a > first) into.append(el('br'))
    const piece = text.slice(a, b)
    into.append(numbers.some((n) => n.place[0] === a) ? el('b', {}, piece) : piece)
  }
  if (first > 0 || last < text.length) {
    const more = el('button', { type: 'button', className: 'more' }, `Show the whole section (${text.length.toLocaleString('en-CA')} characters)`)
    more.onclick = () => fill(node, text, citation, true)
    node.append(last < text.length ? ' … ' : ' ', more)
  }
}

/** Where "(a)" or "(ii)" opens a new line in the printed act. In "under paragraph (a) or (b)" it is only a reference. */
function paragraphs(text) {
  return [...text.matchAll(/(\S+) (?:(and|or) )?(?=\((?:[a-z]{1,2}|[ivx]+)(?:\.\d+)?\) )/g)]
    .filter(([, before, joined]) => /[;,:]$/.test(before) || !(joined || /^(?:sub)?(?:paragraph|section|clause|item)s?$|^(?:to|and|or)$|\)$/.test(before)))
    .map((match) => match.index + match[0].length)
}

// ---- Words ----

const say = (text) => ($('status').textContent = text)
const list = (words) => words.flatMap((word, i) => (i ? [i === words.length - 1 ? ' and ' : ', ', el('i', {}, word)] : [el('i', {}, word)]))
const note = (what, ...words) => $('steps').append(el('li', {}, el('b', {}, what), ' ', ...words))

// ---- Tampering: the same check runs again, without a model ----

let pause
$('writing').addEventListener('input', () => {
  clearTimeout(pause)
  pause = setTimeout(async () => {
    const mine = run
    const quotes = [...$('quotes').querySelectorAll('q')].map((q) => q.textContent)
    const citations = run.draft.citations.map((c, i) => ({ section: c.section, quote: quotes[i] }))
    const body = JSON.stringify({ question: run.question, answer: $('answer').textContent, citations, sections: run.sections })
    const response = await fetch('check', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body })
    if (response.ok && run === mine) judge(await response.json())
  }, 200)
})

$('review').addEventListener('submit', async (event) => {
  event.preventDefault()
  const decision = event.submitter.value
  const body = JSON.stringify({ decision, answer: decision === 'approve' ? $('answer').textContent : null })
  const response = await fetch(`reviews/${run.reviewId}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body })
  $('review').hidden = true
  if (!response.ok) return say('This question is no longer waiting')
  note('Decided', decision === 'approve' ? 'You approved the answer.' : 'You rejected it, so the person who asked gets a polite no.')
  say(decision === 'approve' ? 'Approved by a person: you' : 'Rejected by a person: you')
})

// ---- Start ----

const field = $('question')
field.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return
  event.preventDefault()
  $('ask').requestSubmit()
})
$('ask').addEventListener('submit', (event) => {
  event.preventDefault()
  ask(field.value.trim())
})
for (const button of document.querySelectorAll('.tries button')) {
  button.onclick = () => {
    field.value = button.textContent
    $('ask').requestSubmit()
  }
}

// A question that was asked before, so that there is something to read (and to tamper with) right away
fetch('example.json')
  .then((response) => response.json())
  .then((example) => {
    if (run) return
    run = { question: example.question, sections: example.sections }
    $('asked').textContent = example.question
    show(example)
  })

fetch('about')
  .then((response) => response.json())
  .then(({ models }) => {
    $('model').replaceChildren(...models.map((name) => new Option(name.split('/').pop(), name)))
    $('choose').hidden = models.length < 2
  })
